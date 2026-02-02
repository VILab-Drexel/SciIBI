"""
Transcript Loader - Parse transcript files in JSON and SRT formats

Supported formats:
1. JSON: Speaker-diarized with timestamps
   [{"speaker": "SPEAKER_01", "start": 0.03, "end": 2.6, "text": "..."}]

2. SRT: Standard subtitle format with speaker labels
   1
   00:00:00,030 --> 00:00:02,600
   [SPEAKER_01] Have you found...
"""

import json
from pathlib import Path
from typing import List, Dict, Optional


class TranscriptLoader:
    """Load and format educational video transcript files"""

    def __init__(self):
        self.supported_formats = ['.json', '.srt']

    def load(self, transcript_path: Path) -> List[Dict]:
        """
        Load transcript file, auto-detect format

        Args:
            transcript_path: Path to transcript file

        Returns:
            List of dicts with keys: speaker, start, end, text
        """
        if not transcript_path.exists():
            raise FileNotFoundError(f"Transcript not found: {transcript_path}")

        suffix = transcript_path.suffix.lower()

        if suffix == '.json':
            return self.load_json(transcript_path)
        elif suffix == '.srt':
            return self.load_srt(transcript_path)
        else:
            raise ValueError(f"Unsupported format: {suffix}. "
                           f"Supported: {self.supported_formats}")

    def load_json(self, json_path: Path) -> List[Dict]:
        """
        Load JSON format transcript

        Expected format:
        [
          {
            "speaker": "SPEAKER_01",
            "start": 0.03,
            "end": 2.6,
            "text": "Have you found that you can clone anything else?"
          },
          ...
        ]

        Args:
            json_path: Path to JSON file

        Returns:
            List of utterance dicts
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Validate format
        if not isinstance(data, list):
            raise ValueError(f"JSON must be a list, got {type(data)}")

        for i, item in enumerate(data):
            required_keys = ['speaker', 'start', 'end', 'text']
            missing = [k for k in required_keys if k not in item]
            if missing:
                raise ValueError(f"Utterance {i} missing keys: {missing}")

        return data

    def load_srt(self, srt_path: Path) -> List[Dict]:
        """
        Load SRT format transcript

        Expected format:
        1
        00:00:00,030 --> 00:00:02,600
        [SPEAKER_01] Have you found that you can clone anything else?

        2
        00:00:03,120 --> 00:00:03,940
        [SPEAKER_01] What did you find, Sam?

        Args:
            srt_path: Path to SRT file

        Returns:
            List of utterance dicts
        """
        with open(srt_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Split into subtitle blocks
        blocks = content.strip().split('\n\n')

        utterances = []
        for block in blocks:
            lines = block.strip().split('\n')
            if len(lines) < 3:
                continue

            # Parse timing: "00:00:00,030 --> 00:00:02,600"
            timing_line = lines[1]
            start_str, end_str = timing_line.split(' --> ')
            start_sec = self._srt_time_to_seconds(start_str)
            end_sec = self._srt_time_to_seconds(end_str)

            # Parse text with speaker: "[SPEAKER_01] text..."
            text_line = ' '.join(lines[2:])  # May span multiple lines

            # Extract speaker label
            speaker = "UNKNOWN"
            text = text_line
            if text_line.startswith('[') and ']' in text_line:
                speaker_end = text_line.index(']')
                speaker = text_line[1:speaker_end]
                text = text_line[speaker_end+1:].strip()

            utterances.append({
                'speaker': speaker,
                'start': start_sec,
                'end': end_sec,
                'text': text
            })

        return utterances

    def _srt_time_to_seconds(self, time_str: str) -> float:
        """
        Convert SRT timestamp to seconds
        Format: "00:00:03,120" -> 3.12
        """
        # Replace comma with dot for milliseconds
        time_str = time_str.replace(',', '.')

        # Parse HH:MM:SS.mmm
        parts = time_str.split(':')
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])

        total_seconds = hours * 3600 + minutes * 60 + seconds
        return total_seconds

    def format_for_text_only(
        self,
        transcript: List[Dict],
        include_speaker: bool = True,
        include_time: bool = False
    ) -> str:
        """
        Format transcript as plain text for text-only modality

        Args:
            transcript: List of transcript utterances
            include_speaker: Whether to include speaker labels
            include_time: Whether to include timestamps

        Returns:
            Formatted text string
        """
        lines = []

        for utt in transcript:
            speaker = utt['speaker']
            text = utt['text']
            start = utt['start']

            if include_time and include_speaker:
                # "[00:00:03] SPEAKER_01: What did you find?"
                time_str = self._format_timestamp(start)
                line = f"[{time_str}] {speaker}: {text}"
            elif include_speaker:
                # "SPEAKER_01: What did you find?"
                line = f"{speaker}: {text}"
            elif include_time:
                # "[00:00:03] What did you find?"
                time_str = self._format_timestamp(start)
                line = f"[{time_str}] {text}"
            else:
                # "What did you find?"
                line = text

            lines.append(line)

        return '\n'.join(lines)

    def format_for_multimodal(
        self,
        transcript: List[Dict],
        include_speaker: bool = True,
        max_length: Optional[int] = None
    ) -> str:
        """
        Format transcript for multimodal input (used with video frames)

        Usually no timestamps needed as video frames provide temporal info

        Args:
            transcript: List of transcript utterances
            include_speaker: Whether to include speaker labels
            max_length: Maximum character limit (to avoid overly long prompts)

        Returns:
            Formatted text string
        """
        formatted = self.format_for_text_only(
            transcript,
            include_speaker=include_speaker,
            include_time=False  # Multimodal usually doesn't need timestamps
        )

        if max_length and len(formatted) > max_length:
            # Truncate to specified length
            formatted = formatted[:max_length] + "\n...(transcript truncated)"

        return formatted

    def _format_timestamp(self, seconds: float) -> str:
        """
        Format seconds to MM:SS
        Example: 183.5 -> "03:03"
        """
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins:02d}:{secs:02d}"

    def get_utterances_in_timerange(
        self,
        transcript: List[Dict],
        start_sec: float,
        end_sec: float
    ) -> List[Dict]:
        """
        Get utterances within specified time range

        Used for time alignment (e.g., get transcript for sampled frames time range)

        Args:
            transcript: Full transcript
            start_sec: Start time (seconds)
            end_sec: End time (seconds)

        Returns:
            Utterances within the time range
        """
        filtered = []
        for utt in transcript:
            # If utterance overlaps with time range
            if utt['end'] >= start_sec and utt['start'] <= end_sec:
                filtered.append(utt)

        return filtered


# Convenience function
def load_transcript(
    clip_name: str,
    transcript_dir: Path,
    format_type: str = 'json'
) -> List[Dict]:
    """
    Convenience function: load transcript by clip_name

    Args:
        clip_name: Video clip name (without extension)
        transcript_dir: Transcript file directory
        format_type: 'json' or 'srt'

    Returns:
        List of transcript utterances
    """
    loader = TranscriptLoader()

    if format_type == 'json':
        transcript_path = transcript_dir / f"{clip_name}.json"
    elif format_type == 'srt':
        transcript_path = transcript_dir / f"{clip_name}.srt"
    else:
        raise ValueError(f"Unknown format: {format_type}")

    return loader.load(transcript_path)


if __name__ == "__main__":
    # Test code
    import os
    from pathlib import Path

    # Test path (configurable via environment variables)
    data_root = os.environ.get('SCIIBI_DATA_ROOT', './data')
    transcript_dir = Path(os.environ.get('SCIIBI_TRANSCRIPT_DIR', f'{data_root}/transcripts'))
    test_clip = os.environ.get('SCIIBI_TEST_CLIP', 'sample_clip')

    print("=" * 60)
    print("Testing TranscriptLoader")
    print("=" * 60)

    loader = TranscriptLoader()

    # Test JSON loading
    print("\n1. Loading JSON transcript...")
    json_path = transcript_dir / f"{test_clip}.json"
    if json_path.exists():
        transcript = loader.load_json(json_path)
        print(f"   Loaded {len(transcript)} utterances")
        print(f"   First utterance: {transcript[0]}")

        # Test different formatting options
        print("\n2. Testing formatting options...")

        print("\n   Format: Speaker only")
        formatted = loader.format_for_text_only(transcript, include_speaker=True, include_time=False)
        print(f"   Preview: {formatted[:150]}...")

        print("\n   Format: Speaker + Time")
        formatted = loader.format_for_text_only(transcript, include_speaker=True, include_time=True)
        print(f"   Preview: {formatted[:150]}...")

        print("\n   Format: Text only (no speaker)")
        formatted = loader.format_for_text_only(transcript, include_speaker=False, include_time=False)
        print(f"   Preview: {formatted[:150]}...")

        print("\n   Format: Multimodal (with speaker)")
        formatted = loader.format_for_multimodal(transcript, include_speaker=True)
        print(f"   Length: {len(formatted)} characters")
        print(f"   Preview: {formatted[:150]}...")

        # Test time range filtering
        print("\n3. Testing time range filtering...")
        filtered = loader.get_utterances_in_timerange(transcript, 0, 10)
        print(f"   Utterances in 0-10s: {len(filtered)}")

    else:
        print(f"   JSON file not found: {json_path}")

    # Test SRT loading
    print("\n4. Loading SRT transcript...")
    srt_path = transcript_dir / f"{test_clip}.srt"
    if srt_path.exists():
        transcript_srt = loader.load_srt(srt_path)
        print(f"   Loaded {len(transcript_srt)} utterances from SRT")
        print(f"   First utterance: {transcript_srt[0]}")
    else:
        print(f"   SRT file not found: {srt_path}")

    print("\n" + "=" * 60)
    print("Testing complete!")
    print("=" * 60)
