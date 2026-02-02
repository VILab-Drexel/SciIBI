"""
Data Loader - Unified data loading interface

Supports three modalities:
1. Text-only: Transcript text only
2. Vision+Text: Video frames + transcript text
3. Vision+Audio: Video frames + audio (no transcript)
"""

import os
import pandas as pd
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

from .transcript_loader import TranscriptLoader
from .audio_extractor import AudioExtractor


class EducationDataLoader:
    """Educational video data loader - Supports three modalities"""

    # Default transcript directory (can be overridden via environment variables)
    DEFAULT_TRANSCRIPT_DIR = os.environ.get('SCIIBI_TRANSCRIPT_DIR', './data/transcripts')

    def __init__(
        self,
        csv_path: str,
        video_dir: str,
        transcript_dir: str = None,
        num_frames: int = 8,
        audio_sample_rate: int = 16000
    ):
        """
        Args:
            csv_path: Path to CSV label file
            video_dir: Video file directory (auto-searches subdirectories)
            transcript_dir: Transcript file directory
            num_frames: Number of frames to sample per video
            audio_sample_rate: Audio sample rate (Hz)
        """
        self.csv_path = Path(csv_path)
        self.video_dir = Path(video_dir)

        # Determine transcript directory
        if transcript_dir is not None:
            self.transcript_dir = Path(transcript_dir)
        else:
            self.transcript_dir = Path(self.DEFAULT_TRANSCRIPT_DIR)

        self.num_frames = num_frames
        self.audio_sample_rate = audio_sample_rate

        # Load CSV
        self.df = self._load_csv()

        # Build video path mapping (search all subdirectories)
        self.video_path_map = self._build_video_path_map()

        # Build transcript path mapping (search all subdirectories)
        self.transcript_path_map = self._build_transcript_path_map()

        # Initialize submodules
        self.transcript_loader = TranscriptLoader()
        self.audio_extractor = AudioExtractor(sample_rate=audio_sample_rate)

        print(f"Loaded {len(self.df)} samples from CSV")
        print(f"Video directory: {self.video_dir}")
        print(f"Found {len(self.video_path_map)} video files in subdirectories")
        print(f"Transcript directory: {self.transcript_dir}")
        print(f"Found {len(self.transcript_path_map)} transcript files in subdirectories")

    def _load_csv(self) -> pd.DataFrame:
        """Load CSV file and perform basic validation"""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        # Read CSV, handle column name whitespace
        df = pd.read_csv(self.csv_path, skipinitialspace=True)

        # Clean column names
        df.columns = df.columns.str.strip()

        # Detect CSV format (new vs old format)
        if 'filename' in df.columns and 'row_number' in df.columns:
            # New format: filename + row_number -> generate clip_name
            print("Detected new CSV format (filename + row_number)")
            df['clip_name'] = df.apply(
                lambda row: f"{row['filename'].replace('.txt', '')}-{row['row_number']}",
                axis=1
            )
            # Use label_normalized as label (if exists)
            if 'label_normalized' in df.columns and 'label' not in df.columns:
                df['label'] = df['label_normalized']
        elif 'clip_name' not in df.columns:
            raise ValueError("CSV must contain either 'clip_name' or ('filename' + 'row_number')")

        # Validate required columns
        required_cols = ['clip_name', 'label']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"CSV missing required columns: {missing_cols}")

        # Clean data
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].str.strip()

        return df

    def _build_video_path_map(self) -> Dict[str, Path]:
        """
        Build mapping from video filename to full path
        Auto-searches all subdirectories under video_dir

        Returns:
            Dict[clip_name, full_path]
        """
        video_map = {}

        # Search all .mp4 files (including subdirectories)
        for video_file in self.video_dir.rglob("*.mp4"):
            # Extract clip_name (without .mp4 extension)
            clip_name = video_file.stem
            video_map[clip_name] = video_file

        return video_map

    def _build_transcript_path_map(self) -> Dict[str, Path]:
        """
        Build mapping from transcript filename to full path
        Auto-searches all subdirectories under transcript_dir

        Returns:
            Dict[clip_name, full_path]
        """
        transcript_map = {}

        # Search all .json and .srt files (including subdirectories)
        for transcript_file in self.transcript_dir.rglob("*.json"):
            clip_name = transcript_file.stem
            transcript_map[clip_name] = transcript_file

        for transcript_file in self.transcript_dir.rglob("*.srt"):
            clip_name = transcript_file.stem
            # Only add if no json version exists
            if clip_name not in transcript_map:
                transcript_map[clip_name] = transcript_file

        return transcript_map

    def get_clip_names(self) -> List[str]:
        """Get list of all clip names"""
        return self.df['clip_name'].tolist()

    def get_labels(self, clip_name: str) -> Dict:
        """
        Get label information for a clip

        Args:
            clip_name: Clip name

        Returns:
            Dict containing label and other metadata
        """
        rows = self.df[self.df['clip_name'] == clip_name]
        if len(rows) == 0:
            raise ValueError(f"Clip not found in CSV: {clip_name}")

        row = rows.iloc[0]

        return {
            'clip_name': clip_name,
            'label': row.get('label', ''),
            'description': row.get('description', ''),
            'groundtruth_discourse': row.get('groundtruth_discourse', ''),
            # Compatible with both old and new CSV format time fields
            'start_sec': row.get('start_sec', row.get('start_seconds', 0)),
            'end_sec': row.get('end_sec', row.get('end_seconds', 0)),
            'duration_sec': row.get('duration_sec', row.get('duration_seconds', 0))
        }

    def load_video_frames(
        self,
        clip_name: str,
        num_frames: Optional[int] = None
    ) -> np.ndarray:
        """
        Load frames from video file

        Args:
            clip_name: Clip name
            num_frames: Number of frames to sample, None=use default

        Returns:
            frames array, shape (num_frames, H, W, 3), RGB format
        """
        if num_frames is None:
            num_frames = self.num_frames

        # Use video path mapping to find video file
        if clip_name in self.video_path_map:
            video_path = self.video_path_map[clip_name]
        else:
            # Fallback: try direct path (backward compatibility)
            video_path = self.video_dir / f"{clip_name}.mp4"
            if not video_path.exists():
                raise FileNotFoundError(
                    f"Video not found: {clip_name}\n"
                    f"Searched in: {self.video_dir} and all subdirectories"
                )

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        try:
            # Get video info
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if total_frames == 0:
                raise ValueError(f"Video has 0 frames: {video_path}")

            # Uniformly sample frame indices
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

            frames = []
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()

                if not ret:
                    warnings.warn(f"Failed to read frame {idx} from {clip_name}")
                    continue

                # BGR -> RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)

            if len(frames) != num_frames:
                warnings.warn(
                    f"Expected {num_frames} frames, got {len(frames)} for {clip_name}"
                )

            # Convert to numpy array
            frames_array = np.array(frames)

            return frames_array

        finally:
            cap.release()

    def load_transcript(
        self,
        clip_name: str,
        format_type: str = 'json',
        include_speaker: bool = True,
        include_time: bool = False,
        required: bool = True
    ) -> Tuple[Optional[List[Dict]], Optional[str]]:
        """
        Load transcript

        Args:
            clip_name: Clip name
            format_type: 'json' or 'srt' (ignored if using transcript_path_map)
            include_speaker: Whether to include speaker in formatting
            include_time: Whether to include timestamps in formatting
            required: Whether transcript is required, if False and file not found returns (None, None)

        Returns:
            (raw_transcript, formatted_text) or (None, None) if not required and not found
        """
        # Use transcript_path_map to find file
        if clip_name in self.transcript_path_map:
            transcript_path = self.transcript_path_map[clip_name]
        else:
            # Fallback: try direct path (backward compatibility)
            transcript_path = self.transcript_dir / f"{clip_name}.{format_type}"

            if not transcript_path.exists():
                # If JSON doesn't exist, try SRT
                if format_type == 'json':
                    transcript_path = self.transcript_dir / f"{clip_name}.srt"

            if not transcript_path.exists():
                if not required:
                    return None, None
                raise FileNotFoundError(f"Transcript not found: {clip_name}")

        # Load raw transcript
        raw_transcript = self.transcript_loader.load(transcript_path)

        # Format as text
        formatted_text = self.transcript_loader.format_for_text_only(
            raw_transcript,
            include_speaker=include_speaker,
            include_time=include_time
        )

        return raw_transcript, formatted_text

    def load_audio(
        self,
        clip_name: str,
        align_to_frames: bool = False,
        frame_indices: Optional[List[int]] = None
    ) -> Dict:
        """
        Load audio

        Args:
            clip_name: Clip name
            align_to_frames: Whether to align to sampled video frames
            frame_indices: If align_to_frames=True, provide frame indices

        Returns:
            Dict containing waveform, sample_rate, duration
        """
        # Use video_path_map to find correct video path
        if clip_name in self.video_path_map:
            video_path = self.video_path_map[clip_name]
        else:
            video_path = self.video_dir / f"{clip_name}.mp4"

        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        if align_to_frames and frame_indices is not None:
            # Get video info to calculate fps
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()

            # Extract aligned audio
            audio = self.audio_extractor.extract_aligned_to_frames(
                video_path,
                frame_indices=frame_indices,
                total_frames=total_frames,
                fps=fps
            )
        else:
            # Extract full audio
            audio = self.audio_extractor.extract_from_video(video_path)

        return audio

    def load_data(
        self,
        clip_name: str,
        modality: str = 'text'
    ) -> Dict:
        """
        Load data based on modality

        Args:
            clip_name: Clip name
            modality: 'text' | 'vision_text' | 'vision_audio'

        Returns:
            Dict containing all required data
        """
        if modality not in ['text', 'vision_text', 'vision_audio']:
            raise ValueError(f"Unknown modality: {modality}")

        data = {
            'clip_name': clip_name,
            'modality': modality
        }

        # Load labels
        try:
            labels = self.get_labels(clip_name)
            data['labels'] = labels
        except Exception as e:
            warnings.warn(f"Failed to load labels for {clip_name}: {e}")
            data['labels'] = None

        # Text-only modality
        if modality == 'text':
            try:
                raw_transcript, formatted_text = self.load_transcript(
                    clip_name,
                    include_speaker=True,
                    include_time=False
                )
                data['transcript_raw'] = raw_transcript
                data['transcript_text'] = formatted_text
            except Exception as e:
                raise RuntimeError(f"Failed to load transcript for {clip_name}: {e}")

        # Vision+Text modality
        elif modality == 'vision_text':
            try:
                # Load video frames
                frames = self.load_video_frames(clip_name)
                data['frames'] = frames

                # Load transcript
                raw_transcript, formatted_text = self.load_transcript(
                    clip_name,
                    include_speaker=True,
                    include_time=False
                )
                data['transcript_raw'] = raw_transcript
                data['transcript_text'] = formatted_text

            except Exception as e:
                raise RuntimeError(f"Failed to load vision+text for {clip_name}: {e}")

        # Vision+Audio modality
        elif modality == 'vision_audio':
            try:
                # Load video frames
                frames = self.load_video_frames(clip_name)
                data['frames'] = frames

                # Calculate frame indices (for audio alignment)
                # Use video_path_map to find correct video path
                if clip_name in self.video_path_map:
                    video_path = self.video_path_map[clip_name]
                else:
                    video_path = self.video_dir / f"{clip_name}.mp4"
                cap = cv2.VideoCapture(str(video_path))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()

                frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)

                # Load audio (aligned to frames)
                audio = self.load_audio(
                    clip_name,
                    align_to_frames=True,
                    frame_indices=frame_indices.tolist()
                )
                data['audio'] = audio

            except Exception as e:
                raise RuntimeError(f"Failed to load vision+audio for {clip_name}: {e}")

        return data

    def check_data_availability(self) -> pd.DataFrame:
        """
        Check data availability for all samples

        Returns:
            DataFrame containing file existence status for each sample
        """
        results = []

        for clip_name in self.get_clip_names():
            video_path = self.video_dir / f"{clip_name}.mp4"
            json_path = self.transcript_dir / f"{clip_name}.json"
            srt_path = self.transcript_dir / f"{clip_name}.srt"

            result = {
                'clip_name': clip_name,
                'video_exists': video_path.exists(),
                'json_transcript_exists': json_path.exists(),
                'srt_transcript_exists': srt_path.exists(),
                'has_transcript': json_path.exists() or srt_path.exists()
            }

            results.append(result)

        df = pd.DataFrame(results)

        # Summary statistics
        print("\n" + "=" * 60)
        print("Data Availability Summary")
        print("=" * 60)
        print(f"Total samples: {len(df)}")
        print(f"Video files: {df['video_exists'].sum()} / {len(df)}")
        print(f"JSON transcripts: {df['json_transcript_exists'].sum()} / {len(df)}")
        print(f"SRT transcripts: {df['srt_transcript_exists'].sum()} / {len(df)}")
        print(f"Has any transcript: {df['has_transcript'].sum()} / {len(df)}")

        # Complete samples available
        complete_text = (df['video_exists'] & df['has_transcript']).sum()
        print(f"\nComplete for Text-only: {complete_text} / {len(df)}")
        print(f"Complete for Vision+Text: {complete_text} / {len(df)}")
        print(f"Complete for Vision+Audio: {df['video_exists'].sum()} / {len(df)}")

        # Missing samples
        missing_video = df[~df['video_exists']]
        missing_transcript = df[~df['has_transcript']]

        if len(missing_video) > 0:
            print(f"\nMissing video files ({len(missing_video)}):")
            for name in missing_video['clip_name'].head(5):
                print(f"  - {name}")
            if len(missing_video) > 5:
                print(f"  ... and {len(missing_video) - 5} more")

        if len(missing_transcript) > 0:
            print(f"\nMissing transcripts ({len(missing_transcript)}):")
            for name in missing_transcript['clip_name'].head(5):
                print(f"  - {name}")
            if len(missing_transcript) > 5:
                print(f"  ... and {len(missing_transcript) - 5} more")

        print("=" * 60)

        return df


if __name__ == "__main__":
    # Full test
    print("=" * 70)
    print("COMPREHENSIVE DATA LOADER TESTING")
    print("=" * 70)

    # Initialize - paths should be configured via environment or command line
    # Example: SCIIBI_DATA_ROOT=/path/to/data python data_loader.py
    data_root = os.environ.get('SCIIBI_DATA_ROOT', './data')
    csv_path = os.environ.get('SCIIBI_CSV_PATH', f"{data_root}/dataset.csv")
    video_dir = os.environ.get('SCIIBI_VIDEO_DIR', f"{data_root}/clips")
    transcript_dir = os.environ.get('SCIIBI_TRANSCRIPT_DIR', f"{data_root}/transcripts")

    print("\n1. Initializing DataLoader...")
    loader = EducationDataLoader(
        csv_path=csv_path,
        video_dir=video_dir,
        transcript_dir=transcript_dir,
        num_frames=8
    )

    # Test 2: Check data availability
    print("\n2. Checking data availability for all 65 samples...")
    availability_df = loader.check_data_availability()

    # Save availability report
    report_path = Path("data/data_availability_report.csv")
    availability_df.to_csv(report_path, index=False)
    print(f"\nAvailability report saved to: {report_path}")

    # Test 3: Select available samples for detailed testing
    print("\n3. Detailed testing with available samples...")

    # Find complete available samples
    complete_samples = availability_df[
        availability_df['video_exists'] & availability_df['has_transcript']
    ]['clip_name'].tolist()

    if len(complete_samples) == 0:
        print("No complete samples found!")
        exit(1)

    # Test first 5 complete samples
    test_samples = complete_samples[:5]
    print(f"\nTesting with {len(test_samples)} samples:")
    for sample in test_samples:
        print(f"  - {sample}")

    # Test each modality
    modalities = ['text', 'vision_text', 'vision_audio']

    for modality in modalities:
        print(f"\n{'='*70}")
        print(f"Testing Modality: {modality.upper()}")
        print('='*70)

        for i, clip_name in enumerate(test_samples, 1):
            print(f"\n[{i}/{len(test_samples)}] Loading: {clip_name}")
            print(f"  Modality: {modality}")

            try:
                data = loader.load_data(clip_name, modality=modality)

                print(f"  Labels: {data['labels']['label']}")

                if modality == 'text':
                    print(f"  Transcript: {len(data['transcript_raw'])} utterances")
                    print(f"  Text length: {len(data['transcript_text'])} chars")
                    print(f"  Preview: {data['transcript_text'][:100]}...")

                elif modality == 'vision_text':
                    print(f"  Frames: {data['frames'].shape}")
                    print(f"  Transcript: {len(data['transcript_raw'])} utterances")
                    print(f"  Text length: {len(data['transcript_text'])} chars")

                elif modality == 'vision_audio':
                    print(f"  Frames: {data['frames'].shape}")
                    print(f"  Audio: {data['audio']['waveform'].shape}")
                    print(f"  Audio duration: {data['audio']['duration']:.2f}s")
                    print(f"  Audio sample rate: {data['audio']['sample_rate']}Hz")

            except Exception as e:
                print(f"  Error: {e}")

    # Test 4: Label statistics
    print("\n" + "=" * 70)
    print("4. Label Statistics")
    print("=" * 70)

    label_counts = loader.df['label'].value_counts()
    print("\nMain label distribution:")
    for label, count in label_counts.items():
        print(f"  {label}: {count}")

    print("\n" + "=" * 70)
    print("TESTING COMPLETE!")
    print("=" * 70)
