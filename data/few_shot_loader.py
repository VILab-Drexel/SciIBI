"""
Few-shot Example Loader

Load examples from few_shot_examples.json with complete transcript text
Used for constructing few-shot examples in prompts
"""

import os
import json
import sys
# Project root should be in PYTHONPATH

from pathlib import Path
from typing import Dict, List
from data.data_loader import EducationDataLoader


class FewShotExampleLoader:
    """Load complete few-shot examples (including transcript text)"""

    def __init__(
        self,
        examples_json_path: str = None,
        csv_path: str = None,
        transcript_dir: str = None,
        video_dir: str = None
    ):
        """
        Args:
            examples_json_path: Path to few_shot_examples.json
            csv_path: Path to dataset CSV
            transcript_dir: Transcript directory
            video_dir: Video clips directory
        """
        # Use environment variables as defaults
        data_root = os.environ.get('SCIIBI_DATA_ROOT', './data')
        self.examples_json_path = Path(examples_json_path or os.environ.get(
            'SCIIBI_FEWSHOT_JSON', f'{data_root}/few_shot_examples.json'))
        self.csv_path = csv_path or os.environ.get('SCIIBI_CSV_PATH', f'{data_root}/dataset.csv')
        self.transcript_dir = transcript_dir or os.environ.get('SCIIBI_TRANSCRIPT_DIR', f'{data_root}/transcripts')
        video_dir_path = video_dir or os.environ.get('SCIIBI_VIDEO_DIR', f'{data_root}/clips')

        # Load examples metadata
        with open(self.examples_json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.metadata = data['metadata']
            self.examples_metadata = data['examples']

        # Initialize data loader (auto-searches subdirectories)
        self.data_loader = EducationDataLoader(
            csv_path=self.csv_path,
            video_dir=video_dir_path,
            transcript_dir=self.transcript_dir
        )

        # Store complete few-shot examples (with transcript)
        self.examples_with_text = {}

    def load_all_examples(self, include_vision: bool = False) -> Dict[str, List[Dict]]:
        """
        Load complete data for all few-shot examples

        Args:
            include_vision: Whether to load video frames (for vision few-shot)

        Returns:
            Dict[category -> List[example_dict]]
            example_dict contains: clip_name, subcategory, description, transcript_text, frames(optional)
        """
        vision_str = " with vision frames" if include_vision else ""
        print(f"Loading few-shot examples with transcript text{vision_str}...")

        for category, examples_list in self.examples_metadata.items():
            print(f"\n{category}: Loading {len(examples_list)} examples...")

            examples_with_text = []

            for ex in examples_list:
                clip_name = ex['clip_name']

                try:
                    # Load transcript (and optional video frames)
                    modality = 'vision_text' if include_vision else 'text'
                    data = self.data_loader.load_data(clip_name, modality=modality)
                    transcript_text = data.get('transcript_text', '')

                    # Build complete example
                    full_example = {
                        'clip_name': clip_name,
                        'category': category,
                        'subcategory': ex['subcategory'],
                        'description': ex['description'],
                        'contrastive_note': ex.get('contrastive_note', ''),
                        'cot_reasoning': ex.get('cot_reasoning', ''),
                        'transcript_text': transcript_text,
                        'duration': ex.get('duration', 0)  # duration is optional
                    }

                    # If video frames were loaded, add to example
                    if include_vision and 'frames' in data:
                        full_example['frames'] = data['frames']
                        frame_info = f", {data['frames'].shape[0]} frames"
                    else:
                        frame_info = ""

                    examples_with_text.append(full_example)
                    print(f"  - {clip_name}: {len(transcript_text)} chars{frame_info}")

                except Exception as e:
                    print(f"  ! Error loading {clip_name}: {e}")
                    continue

            self.examples_with_text[category] = examples_with_text

        print(f"\nLoaded {sum(len(v) for v in self.examples_with_text.values())} examples total")
        return self.examples_with_text

    def get_examples_for_category(self, category: str, num_examples: int = 3) -> List[Dict]:
        """
        Get few-shot examples for specified category

        Args:
            category: 'Big Idea' | 'Discourse 1' | 'Discourse 2' | 'Discourse 3'
            num_examples: Number of examples to return

        Returns:
            List of example dicts
        """
        if not self.examples_with_text:
            self.load_all_examples()

        examples = self.examples_with_text.get(category, [])
        return examples[:num_examples]

    def get_all_examples_for_layer1(self, num_per_category: int = 1) -> List[Dict]:
        """
        Get Layer 1 few-shot examples (select num_per_category from each of 4 categories)

        Args:
            num_per_category: Number of examples to select per category

        Returns:
            List of examples (mixed from all categories)
        """
        if not self.examples_with_text:
            self.load_all_examples()

        all_examples = []
        for category in ['Big Idea', 'Discourse 1', 'Discourse 2', 'Discourse 3']:
            examples = self.get_examples_for_category(category, num_per_category)
            all_examples.extend(examples)

        return all_examples

    def format_example_for_prompt(self, example: Dict, include_answer: bool = True) -> str:
        """
        Format example as text for use in prompt

        Args:
            example: Example dict
            include_answer: Whether to include answer (for few-shot demonstration)

        Returns:
            Formatted text
        """
        parts = []

        # Transcript
        parts.append("Transcript:")
        parts.append("---")
        parts.append(example['transcript_text'])
        parts.append("---")

        if include_answer:
            # Simplified reasoning (based on description)
            reasoning = f"This is a {example['category']} example. {example['description']}"
            parts.append(f"\nReasoning: {reasoning}")
            parts.append(f"Answer: {example['category']}")

        return "\n".join(parts)


def test_few_shot_loader():
    """Test few-shot loader"""
    print("=" * 80)
    print("TESTING FEW-SHOT EXAMPLE LOADER")
    print("=" * 80 + "\n")

    # Initialize loader
    loader = FewShotExampleLoader()

    # Load all examples
    examples = loader.load_all_examples()

    # Test: Get Big Idea examples
    print("\n" + "=" * 80)
    print("TEST: Get Big Idea examples")
    print("=" * 80)

    big_idea_examples = loader.get_examples_for_category('Big Idea', num_examples=2)
    for i, ex in enumerate(big_idea_examples, 1):
        print(f"\nExample {i}:")
        print(f"  Clip: {ex['clip_name']}")
        print(f"  Subcategory: {ex['subcategory']}")
        print(f"  Transcript length: {len(ex['transcript_text'])} chars")
        print(f"  Description: {ex['description']}")

    # Test: Format for prompt
    print("\n" + "=" * 80)
    print("TEST: Format for prompt")
    print("=" * 80)

    if big_idea_examples:
        formatted = loader.format_example_for_prompt(big_idea_examples[0], include_answer=True)
        print(formatted[:500] + "..." if len(formatted) > 500 else formatted)

    # Test: Get Layer 1 mixed examples
    print("\n" + "=" * 80)
    print("TEST: Get Layer 1 mixed examples (1 per category)")
    print("=" * 80)

    layer1_examples = loader.get_all_examples_for_layer1(num_per_category=1)
    for i, ex in enumerate(layer1_examples, 1):
        print(f"{i}. {ex['category']} - {ex['clip_name']}")

    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    test_few_shot_loader()
