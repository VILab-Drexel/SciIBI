"""
Audio Extractor - Extract audio from video files

Used for Vision+Audio modality (Qwen3-Omni)
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np


class AudioExtractor:
    """Extract audio from video files"""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1
    ):
        """
        Args:
            sample_rate: Audio sample rate (Hz)
            channels: Number of audio channels (1=mono, 2=stereo)
        """
        self.sample_rate = sample_rate
        self.channels = channels

        # Check if ffmpeg is available
        self._check_ffmpeg()

    def _check_ffmpeg(self):
        """Check if ffmpeg is installed"""
        try:
            subprocess.run(
                ['ffmpeg', '-version'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError(
                "ffmpeg not found. Please install ffmpeg:\n"
                "  Ubuntu/Debian: sudo apt-get install ffmpeg\n"
                "  MacOS: brew install ffmpeg"
            )

    def extract_from_video(
        self,
        video_path: Path,
        start_time: Optional[float] = None,
        duration: Optional[float] = None
    ) -> Dict:
        """
        Extract audio from video file

        Args:
            video_path: Path to video file
            start_time: Start time (seconds), None=from beginning
            duration: Duration (seconds), None=to end

        Returns:
            Dict containing:
                - waveform: np.array (samples,) or (samples, channels)
                - sample_rate: int
                - duration: float (seconds)
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Create temporary audio file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            temp_audio_path = tmp_file.name

        try:
            # Build ffmpeg command
            cmd = ['ffmpeg', '-i', str(video_path)]

            # Add time range parameters
            if start_time is not None:
                cmd.extend(['-ss', str(start_time)])
            if duration is not None:
                cmd.extend(['-t', str(duration)])

            # Audio parameters
            cmd.extend([
                '-vn',  # No video
                '-acodec', 'pcm_s16le',  # PCM 16-bit
                '-ar', str(self.sample_rate),  # Sample rate
                '-ac', str(self.channels),  # Number of channels
                '-y',  # Overwrite output file
                temp_audio_path
            ])

            # Run ffmpeg
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )

            # Read audio file
            waveform, sr = self._read_wav(temp_audio_path)

            # Calculate duration
            audio_duration = len(waveform) / sr

            return {
                'waveform': waveform,
                'sample_rate': sr,
                'duration': audio_duration
            }

        except subprocess.CalledProcessError as e:
            error_msg = e.stderr.decode('utf-8') if e.stderr else str(e)
            raise RuntimeError(f"ffmpeg failed: {error_msg}")

        finally:
            # Clean up temporary file
            Path(temp_audio_path).unlink(missing_ok=True)

    def _read_wav(self, wav_path: str) -> Tuple[np.ndarray, int]:
        """
        Read WAV file as numpy array

        Uses standard library wave module to avoid librosa dependency

        Args:
            wav_path: Path to WAV file

        Returns:
            (waveform, sample_rate)
        """
        import wave
        import struct

        with wave.open(wav_path, 'rb') as wav_file:
            # Get parameters
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            framerate = wav_file.getframerate()
            n_frames = wav_file.getnframes()

            # Read audio data
            frames = wav_file.readframes(n_frames)

            # Parse into numpy array
            if sample_width == 2:  # 16-bit PCM
                dtype = np.int16
                fmt = f'{n_frames * n_channels}h'
            elif sample_width == 4:  # 32-bit PCM
                dtype = np.int32
                fmt = f'{n_frames * n_channels}i'
            else:
                raise ValueError(f"Unsupported sample width: {sample_width}")

            # Unpack data
            samples = struct.unpack(fmt, frames)
            waveform = np.array(samples, dtype=dtype)

            # Reshape to (samples, channels)
            if n_channels > 1:
                waveform = waveform.reshape(-1, n_channels)

            # Convert to float32, normalize to [-1, 1]
            waveform = waveform.astype(np.float32)
            max_val = float(np.iinfo(dtype).max)
            waveform = waveform / max_val

            # If mono, flatten
            if n_channels == 1 and len(waveform.shape) > 1:
                waveform = waveform.flatten()

            return waveform, framerate

    def extract_aligned_to_frames(
        self,
        video_path: Path,
        frame_indices: list,
        total_frames: int,
        fps: float
    ) -> Dict:
        """
        Extract audio segment aligned to sampled frames

        For example, if frames 0, 10, 20 are sampled, extract audio for frames 0-20

        Args:
            video_path: Path to video file
            frame_indices: List of sampled frame indices
            total_frames: Total number of frames in video
            fps: Video frame rate

        Returns:
            Audio dictionary (waveform, sample_rate, duration)
        """
        # Calculate time range
        start_frame = min(frame_indices)
        end_frame = max(frame_indices)

        start_time = start_frame / fps
        end_time = end_frame / fps
        duration = end_time - start_time

        # Extract audio
        return self.extract_from_video(
            video_path,
            start_time=start_time,
            duration=duration
        )

    def get_audio_info(self, video_path: Path) -> Dict:
        """
        Get audio information from video (without extracting audio)

        Args:
            video_path: Path to video file

        Returns:
            Dict containing audio information
        """
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-select_streams', 'a:0',
            '-show_entries', 'stream=codec_name,sample_rate,channels,duration',
            '-of', 'json',
            str(video_path)
        ]

        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )

            import json
            info = json.loads(result.stdout.decode('utf-8'))

            if 'streams' not in info or len(info['streams']) == 0:
                raise ValueError(f"No audio stream found in {video_path}")

            stream = info['streams'][0]

            return {
                'codec': stream.get('codec_name'),
                'sample_rate': int(stream.get('sample_rate', 0)),
                'channels': int(stream.get('channels', 0)),
                'duration': float(stream.get('duration', 0.0))
            }

        except subprocess.CalledProcessError as e:
            error_msg = e.stderr.decode('utf-8') if e.stderr else str(e)
            raise RuntimeError(f"ffprobe failed: {error_msg}")


# Convenience function
def extract_audio(
    clip_name: str,
    video_dir: Path,
    sample_rate: int = 16000
) -> Dict:
    """
    Convenience function: extract full audio from clip

    Args:
        clip_name: Video clip name (without extension)
        video_dir: Video file directory
        sample_rate: Audio sample rate

    Returns:
        Audio dictionary (waveform, sample_rate, duration)
    """
    extractor = AudioExtractor(sample_rate=sample_rate)
    video_path = video_dir / f"{clip_name}.mp4"
    return extractor.extract_from_video(video_path)


if __name__ == "__main__":
    # Test code
    import os
    from pathlib import Path

    print("=" * 60)
    print("Testing AudioExtractor")
    print("=" * 60)

    # Test path (configurable via environment variables)
    data_root = os.environ.get('SCIIBI_DATA_ROOT', './data')
    video_dir = Path(os.environ.get('SCIIBI_VIDEO_DIR', f'{data_root}/clips'))
    test_clip = os.environ.get('SCIIBI_TEST_CLIP', 'sample_clip')
    video_path = video_dir / f"{test_clip}.mp4"

    if not video_path.exists():
        print(f"Test video not found: {video_path}")
        print("  Please check the video directory path")
        exit(1)

    print(f"\nTest video: {test_clip}.mp4")

    extractor = AudioExtractor(sample_rate=16000, channels=1)

    # Test 1: Get audio info
    print("\n1. Getting audio info...")
    try:
        info = extractor.get_audio_info(video_path)
        print(f"   Codec: {info['codec']}")
        print(f"   Sample rate: {info['sample_rate']} Hz")
        print(f"   Channels: {info['channels']}")
        print(f"   Duration: {info['duration']:.2f} seconds")
    except Exception as e:
        print(f"   Error: {e}")

    # Test 2: Extract full audio
    print("\n2. Extracting full audio...")
    try:
        audio = extractor.extract_from_video(video_path)
        print(f"   Waveform shape: {audio['waveform'].shape}")
        print(f"   Sample rate: {audio['sample_rate']} Hz")
        print(f"   Duration: {audio['duration']:.2f} seconds")
        print(f"   Waveform range: [{audio['waveform'].min():.3f}, {audio['waveform'].max():.3f}]")
    except Exception as e:
        print(f"   Error: {e}")

    # Test 3: Extract audio segment (first 5 seconds)
    print("\n3. Extracting first 5 seconds...")
    try:
        audio_clip = extractor.extract_from_video(
            video_path,
            start_time=0,
            duration=5.0
        )
        print(f"   Waveform shape: {audio_clip['waveform'].shape}")
        print(f"   Duration: {audio_clip['duration']:.2f} seconds")
    except Exception as e:
        print(f"   Error: {e}")

    # Test 4: Extract audio aligned to frames
    print("\n4. Extracting audio aligned to frames...")
    try:
        # Simulate: sample 8 frames, assume 30fps, 900 total frames (30 second video)
        frame_indices = [0, 128, 256, 384, 512, 640, 768, 896]
        fps = 30.0
        total_frames = 900

        audio_aligned = extractor.extract_aligned_to_frames(
            video_path,
            frame_indices=frame_indices,
            total_frames=total_frames,
            fps=fps
        )
        print(f"   Extracted audio for frames {min(frame_indices)} to {max(frame_indices)}")
        print(f"   Duration: {audio_aligned['duration']:.2f} seconds")
        print(f"   Expected: ~{(max(frame_indices) - min(frame_indices)) / fps:.2f} seconds")
    except Exception as e:
        print(f"   Error: {e}")

    print("\n" + "=" * 60)
    print("Testing complete!")
    print("=" * 60)
