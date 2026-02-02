"""
Layer 2 Prompts - Subcategory Classification Prompts

Subcategory classification prompts for 4 main categories:
1. Big Idea: 3 quality levels
2. Discourse 1: 3 quality levels
3. Discourse 2: 4 quality levels
4. Discourse 3: 4 quality levels

Design principles:
- Support zero-shot and few-shot
- Conservative prediction
- Clear output format
- Chain-of-Thought reasoning
"""

from typing import Dict, List


class Layer2PromptBuilder:
    """Layer 2 Subcategory Classification Prompt Builder"""

    def __init__(self, use_few_shot: bool = False):
        """
        Initialize subcategory definitions

        Args:
            use_few_shot: Whether to use few-shot (default False for backward compatibility)
        """
        self.use_few_shot = use_few_shot
        self.few_shot_loader = None

        if use_few_shot:
            # Dynamic import to avoid circular dependency
            import sys
            # Project root should be in PYTHONPATH
            from data.few_shot_loader import FewShotExampleLoader
            self.few_shot_loader = FewShotExampleLoader()
            self.few_shot_loader.load_all_examples()

        # 3 subcategories for Big Idea (higher number = higher quality)
        self.big_idea_subcategories = {
            3: {
                'name': 'Subcategory 3: Explanatory model focus',
                'description': (
                    'The teacher explicitly uses explanatory models to link observable '
                    'phenomena to underlying mechanisms. Focus is on how models explain '
                    'the "why" and "how" of natural phenomena at a deeper, mechanistic level.'
                ),
                'key_indicators': [
                    'Uses models to explain causal mechanisms',
                    'Links observable to unobservable processes',
                    'Emphasizes explanatory power of models',
                    'Discusses model-based reasoning about phenomena'
                ]
            },
            2: {
                'name': 'Subcategory 2: Focus on observable processes',
                'description': (
                    'The teacher focuses on observable processes and patterns, but may not '
                    'deeply connect them to underlying mechanisms or models. Discusses what '
                    'can be seen and measured.'
                ),
                'key_indicators': [
                    'Emphasizes observable patterns and processes',
                    'Discusses what can be directly seen or measured',
                    'May mention models but without deep mechanistic explanation',
                    'Focus on describing processes rather than explaining mechanisms'
                ]
            },
            1: {
                'name': 'Subcategory 1: Focus on topic or "things"',
                'description': (
                    'The teacher focuses on topics, facts, or objects without connecting '
                    'to processes or models. Emphasis is on "what" things are rather than '
                    '"how" or "why" they work.'
                ),
                'key_indicators': [
                    'Discusses topics, facts, or vocabulary',
                    'Names things or objects without explaining processes',
                    'Minimal connection to underlying mechanisms',
                    'Focus on "what" rather than "how" or "why"'
                ]
            }
        }

        # 3 subcategories for Discourse 1
        self.discourse1_subcategories = {
            3: {
                'name': 'Subcategory 3: Referencing students\' ideas and adapts instruction',
                'description': (
                    'The teacher explicitly references specific student ideas and uses them '
                    'to adapt instruction in real-time. Shows clear evidence of listening to '
                    'student thinking and adjusting teaching accordingly.'
                ),
                'key_indicators': [
                    'Explicitly references specific student ideas',
                    'Adapts instruction based on student input',
                    'Builds on student thinking in real-time',
                    'Shows evidence of responsive teaching'
                ]
            },
            2: {
                'name': 'Subcategory 2: Eliciting students\' initial and unfolding understandings',
                'description': (
                    'The teacher actively elicits student thinking and ideas through questions '
                    'and prompts, but may not explicitly adapt instruction based on responses. '
                    'Focus is on bringing out student ideas.'
                ),
                'key_indicators': [
                    'Asks questions to elicit student thinking',
                    'Encourages students to share their ideas',
                    'Listens to student responses',
                    'May not visibly adapt instruction based on responses'
                ]
            },
            1: {
                'name': 'Subcategory 1: Monitoring and reteaching ideas',
                'description': (
                    'The teacher checks for understanding or reteaches content, but without '
                    'deeply eliciting student thinking or adapting instruction. Focus is on '
                    'monitoring whether students got the correct answer.'
                ),
                'key_indicators': [
                    'Checks for correct answers',
                    'Reteaches or clarifies content',
                    'Minimal elicitation of student reasoning',
                    'Focus on correctness rather than student thinking'
                ]
            }
        }

        # 4 subcategories for Discourse 2
        self.discourse2_subcategories = {
            4: {
                'name': 'Subcategory 4: Model-based inquiry focus',
                'description': (
                    'The teacher frames the activity around developing, testing, or using '
                    'models to make sense of phenomena. The intellectual work is centered on '
                    'model-based reasoning and inquiry.'
                ),
                'key_indicators': [
                    'Activity focuses on developing or testing models',
                    'Frames work around model-based reasoning',
                    'Emphasizes using models to explain phenomena',
                    'Connects investigation to model development'
                ]
            },
            3: {
                'name': 'Subcategory 3: Linking concepts within and across investigations',
                'description': (
                    'The teacher frames the activity by linking science concepts within the '
                    'current investigation or across multiple investigations. Focus is on '
                    'conceptual connections and patterns.'
                ),
                'key_indicators': [
                    'Links concepts within or across investigations',
                    'Emphasizes conceptual patterns and relationships',
                    'Connects current work to previous investigations',
                    'Frames work around big ideas or principles'
                ]
            },
            2: {
                'name': 'Subcategory 2: Discovering or confirming science ideas',
                'description': (
                    'The teacher frames the activity as discovering or confirming scientific '
                    'ideas or principles. Focus is on finding answers or verifying concepts '
                    'through investigation.'
                ),
                'key_indicators': [
                    'Frames activity as discovering science ideas',
                    'Emphasizes finding or confirming concepts',
                    'Focuses on getting to the "right" answer',
                    'Activity used to verify or demonstrate principles'
                ]
            },
            1: {
                'name': 'Subcategory 1: Primarily focusing on procedure',
                'description': (
                    'The teacher primarily focuses on the procedures and steps of the activity. '
                    'Emphasis is on what to do and how to do it, rather than on the intellectual '
                    'work or science ideas.'
                ),
                'key_indicators': [
                    'Focuses on procedural steps and logistics',
                    'Emphasizes what to do and how to do it',
                    'Minimal framing of intellectual work',
                    'Little connection to science concepts or ideas'
                ]
            }
        }

        # 4 subcategories for Discourse 3
        self.discourse3_subcategories = {
            4: {
                'name': 'Subcategory 4: Causal explanation',
                'description': (
                    'The teacher presses students to construct causal explanations that explain '
                    '"why" something happens with clear cause-and-effect reasoning. Explanations '
                    'include mechanisms and evidence.'
                ),
                'key_indicators': [
                    'Presses for causal "why" explanations',
                    'Emphasizes cause-and-effect reasoning',
                    'Requires mechanisms and evidence',
                    'Focuses on building complete scientific explanations'
                ]
            },
            3: {
                'name': 'Subcategory 3: "How/partial why" explanation',
                'description': (
                    'The teacher presses for explanations of "how" something works or partial '
                    '"why" explanations. May include some reasoning but not full causal mechanisms.'
                ),
                'key_indicators': [
                    'Asks students to explain "how" something works',
                    'May ask partial "why" questions',
                    'Encourages reasoning but not necessarily full causal chains',
                    'Some evidence and justification required'
                ]
            },
            2: {
                'name': 'Subcategory 2: "What happened" explanation',
                'description': (
                    'The teacher asks students to describe or explain "what happened" in their '
                    'observations or investigations. Focus is on describing results rather than '
                    'explaining causes.'
                ),
                'key_indicators': [
                    'Asks students to describe what happened',
                    'Focus on observations and results',
                    'Minimal press for causal reasoning',
                    'Describing rather than explaining'
                ]
            },
            1: {
                'name': 'Subcategory 1: No press for scientific explanation',
                'description': (
                    'The teacher does not press students for scientific explanations. Questions '
                    'may be procedural, factual, or yes/no without requiring reasoning or justification.'
                ),
                'key_indicators': [
                    'No press for explanations or reasoning',
                    'Questions are procedural or factual',
                    'Yes/no or one-word answers acceptable',
                    'No emphasis on justification or evidence'
                ]
            }
        }

    def _get_subcategories_for_main_class(self, main_class: str) -> Dict:
        """Get subcategory definitions for specified main class"""
        mapping = {
            'Big Idea': self.big_idea_subcategories,
            'Discourse 1': self.discourse1_subcategories,
            'Discourse 2': self.discourse2_subcategories,
            'Discourse 3': self.discourse3_subcategories
        }
        return mapping.get(main_class, {})

    def build_subcategory_definitions_text(self, main_class: str) -> str:
        """Build subcategory definitions text"""
        subcategories = self._get_subcategories_for_main_class(main_class)

        if not subcategories:
            raise ValueError(f"Unknown main class: {main_class}")

        lines = []
        lines.append(f"SUBCATEGORY DEFINITIONS FOR {main_class.upper()}:\n")
        lines.append(f"(Higher numbers indicate higher teaching quality)\n")

        # Sort from high to low
        for level in sorted(subcategories.keys(), reverse=True):
            info = subcategories[level]
            lines.append(f"{level}. {info['name']}")
            lines.append(f"   {info['description']}")
            lines.append(f"   Key indicators:")
            for indicator in info['key_indicators']:
                lines.append(f"   - {indicator}")
            lines.append("")

        return "\n".join(lines)

    def build_text_only_prompt(
        self,
        main_class: str,
        transcript_text: str,
        include_few_shot: bool = True
    ) -> str:
        """
        Build Layer 2 prompt for text-only modality

        Args:
            main_class: Layer 1 predicted main class (Big Idea, Discourse 1/2/3)
            transcript_text: Formatted transcript text
            include_few_shot: Whether to include few-shot examples

        Returns:
            Complete prompt
        """
        subcategories = self._get_subcategories_for_main_class(main_class)
        if not subcategories:
            raise ValueError(f"Unknown main class: {main_class}")

        num_subcategories = len(subcategories)
        subcategory_list = " | ".join([f"Subcategory {i}" for i in sorted(subcategories.keys())])

        prompt_parts = []

        # 1. Task description
        prompt_parts.append("You are an expert in analyzing classroom teaching practices.\n")
        prompt_parts.append(f"TASK: This teaching moment has been classified as '{main_class}'.")
        prompt_parts.append(f"Now classify it into ONE of the {num_subcategories} quality levels (subcategories).\n")

        # 2. Subcategory definitions
        prompt_parts.append(self.build_subcategory_definitions_text(main_class))

        # 3. Few-shot examples (if needed) - 1 example per category
        if include_few_shot and self.few_shot_loader:
            prompt_parts.append("EXAMPLES:")
            prompt_parts.append("---------------")
            examples = self.few_shot_loader.get_examples_for_category(main_class, num_examples=1)
            for i, ex in enumerate(examples, 1):
                prompt_parts.append(f"\n{i}. Transcript:")
                prompt_parts.append("---")
                prompt_parts.append(ex['transcript_text'])  # Full transcript, no truncation
                prompt_parts.append("---")
                prompt_parts.append(f"Reasoning: {ex['description']}")
                prompt_parts.append(f"Answer: Subcategory {ex['subcategory']}\n")
            prompt_parts.append("---------------\n")

        # 4. Input data
        prompt_parts.append("INPUT:")
        prompt_parts.append("Classroom transcript with speaker labels:\n")
        prompt_parts.append("---")
        prompt_parts.append(transcript_text)
        prompt_parts.append("---\n")

        # 5. Instructions
        prompt_parts.append("INSTRUCTIONS:")
        prompt_parts.append("1. Carefully read the entire transcript")
        prompt_parts.append(f"2. Identify the quality level of the '{main_class}' teaching practice")
        prompt_parts.append(f"3. Compare against the {num_subcategories} subcategory definitions")
        prompt_parts.append("4. Be CONSERVATIVE: Only select a subcategory if you are confident")
        prompt_parts.append("5. Remember: Higher numbers = higher teaching quality")
        prompt_parts.append("6. Provide step-by-step reasoning (Chain-of-Thought)")
        prompt_parts.append("7. Select the ONE subcategory that best matches\n")

        # 6. Output format
        prompt_parts.append("OUTPUT FORMAT:")
        prompt_parts.append("Reasoning: [Your step-by-step analysis in 2-3 sentences]")
        prompt_parts.append(f"Answer: [Exactly one of: {subcategory_list}]\n")

        prompt_parts.append("IMPORTANT:")
        prompt_parts.append("- Output ONLY the reasoning and answer, nothing else")
        prompt_parts.append(f"- Answer must be exactly one of the {num_subcategories} subcategories")
        prompt_parts.append("- Use the format 'Subcategory N' where N is the level number")

        return "\n".join(prompt_parts)

    def build_vision_text_prompt(
        self,
        main_class: str,
        transcript_text: str,
        num_frames: int = 8,
        include_few_shot: bool = True
    ) -> str:
        """
        Build Layer 2 prompt for Vision+Text modality

        Args:
            main_class: Layer 1 predicted main class
            transcript_text: Formatted transcript text
            num_frames: Number of video frames
            include_few_shot: Whether to include few-shot examples

        Returns:
            Complete prompt
        """
        subcategories = self._get_subcategories_for_main_class(main_class)
        if not subcategories:
            raise ValueError(f"Unknown main class: {main_class}")

        num_subcategories = len(subcategories)
        subcategory_list = " | ".join([f"Subcategory {i}" for i in sorted(subcategories.keys())])

        prompt_parts = []

        # 1. Task description
        prompt_parts.append("You are an expert in analyzing classroom teaching practices.\n")
        prompt_parts.append(f"TASK: This teaching moment has been classified as '{main_class}'.")
        prompt_parts.append(f"Now classify it into ONE of the {num_subcategories} quality levels (subcategories).\n")

        # 2. Subcategory definitions
        prompt_parts.append(self.build_subcategory_definitions_text(main_class))

        # 3. Few-shot examples (if needed) - vision few-shot temporarily disabled
        # if include_few_shot and self.few_shot_loader:
        #     prompt_parts.append("EXAMPLES:")
        #     prompt_parts.append("---------------")
        #     examples = self.few_shot_loader.get_examples_for_category(main_class, num_examples=1)
        #     for i, ex in enumerate(examples, 1):
        #         prompt_parts.append(f"\n{i}. [Images and transcript would be shown here]")
        #         prompt_parts.append(f"Reasoning: {ex['description']}")
        #         prompt_parts.append(f"Answer: Subcategory {ex['subcategory']}\n")
        #     prompt_parts.append("---------------\n")

        # 4. Input data description
        prompt_parts.append("INPUT:")
        prompt_parts.append(f"- Video: {num_frames} key frames from the classroom teaching moment")
        prompt_parts.append("- Transcript: Classroom dialogue with speaker labels\n")
        prompt_parts.append("Transcript:")
        prompt_parts.append("---")
        prompt_parts.append(transcript_text)
        prompt_parts.append("---\n")

        # 5. Instructions (multimodal specific)
        prompt_parts.append("INSTRUCTIONS:")
        prompt_parts.append("1. Observe the video frames for visual teaching behaviors:")
        prompt_parts.append("   - Teacher gestures, demonstrations, and materials")
        prompt_parts.append("   - Student engagement and interaction patterns")
        prompt_parts.append("   - Board work, models, or visual aids")
        prompt_parts.append("2. Read the transcript for discourse content and quality")
        prompt_parts.append("3. Combine visual and verbal information")
        prompt_parts.append(f"4. Identify the quality level of the '{main_class}' practice")
        prompt_parts.append("5. Be CONSERVATIVE: Only select if confident")
        prompt_parts.append("6. Remember: Higher numbers = higher teaching quality")
        prompt_parts.append("7. Provide step-by-step reasoning")
        prompt_parts.append("8. Select the ONE subcategory that best matches\n")

        # 6. Output format
        prompt_parts.append("OUTPUT FORMAT:")
        prompt_parts.append("Reasoning: [Your analysis combining visual and verbal cues, 2-3 sentences]")
        prompt_parts.append(f"Answer: [Exactly one of: {subcategory_list}]\n")

        prompt_parts.append("IMPORTANT:")
        prompt_parts.append("- Consider BOTH visual and verbal information")
        prompt_parts.append("- Output ONLY reasoning and answer")
        prompt_parts.append(f"- Answer must be exactly one of the {num_subcategories} subcategories")

        return "\n".join(prompt_parts)

    def build_vision_audio_prompt(
        self,
        main_class: str,
        num_frames: int = 8,
        include_few_shot: bool = True
    ) -> str:
        """
        Build Layer 2 prompt for Vision+Audio modality

        Args:
            main_class: Layer 1 predicted main class
            num_frames: Number of video frames
            include_few_shot: Whether to include few-shot examples

        Returns:
            Complete prompt
        """
        subcategories = self._get_subcategories_for_main_class(main_class)
        if not subcategories:
            raise ValueError(f"Unknown main class: {main_class}")

        num_subcategories = len(subcategories)
        subcategory_list = " | ".join([f"Subcategory {i}" for i in sorted(subcategories.keys())])

        prompt_parts = []

        # 1. Task description
        prompt_parts.append("You are an expert in analyzing classroom teaching practices.\n")
        prompt_parts.append(f"TASK: This teaching moment has been classified as '{main_class}'.")
        prompt_parts.append(f"Now classify it into ONE of the {num_subcategories} quality levels (subcategories).\n")

        # 2. Subcategory definitions
        prompt_parts.append(self.build_subcategory_definitions_text(main_class))

        # 3. Few-shot examples (if needed) - vision+audio few-shot temporarily disabled
        # if include_few_shot and self.few_shot_loader:
        #     prompt_parts.append("EXAMPLES:")
        #     prompt_parts.append("---------------")
        #     examples = self.few_shot_loader.get_examples_for_category(main_class, num_examples=1)
        #     for i, ex in enumerate(examples, 1):
        #         prompt_parts.append(f"\n{i}. [Images and audio would be shown here]")
        #         prompt_parts.append(f"Reasoning: {ex['description']}")
        #         prompt_parts.append(f"Answer: Subcategory {ex['subcategory']}\n")
        #     prompt_parts.append("---------------\n")

        # 4. Input data description
        prompt_parts.append("INPUT:")
        prompt_parts.append(f"- Video: {num_frames} key frames from the classroom")
        prompt_parts.append("- Audio: Classroom sounds and speech\n")

        # 5. Instructions (audio-visual specific)
        prompt_parts.append("INSTRUCTIONS:")
        prompt_parts.append("1. Observe the video frames for visual cues:")
        prompt_parts.append("   - Teacher behaviors, gestures, and demonstrations")
        prompt_parts.append("   - Student participation and engagement")
        prompt_parts.append("   - Classroom materials and visual aids")
        prompt_parts.append("2. Listen to the audio for:")
        prompt_parts.append("   - Tone, emphasis, and speaking patterns")
        prompt_parts.append("   - Interaction patterns (Q&A, discussion, lecture)")
        prompt_parts.append("   - Student voice presence and participation")
        prompt_parts.append("   - Teaching discourse quality indicators")
        prompt_parts.append("3. Combine visual and auditory information")
        prompt_parts.append(f"4. Identify the quality level of the '{main_class}' practice")
        prompt_parts.append("5. Be CONSERVATIVE: Only select if confident")
        prompt_parts.append("6. Remember: Higher numbers = higher teaching quality")
        prompt_parts.append("7. Provide step-by-step reasoning")
        prompt_parts.append("8. Select the ONE subcategory that best matches\n")

        # 6. Output format
        prompt_parts.append("OUTPUT FORMAT:")
        prompt_parts.append("Reasoning: [Your analysis combining visual and audio cues, 2-3 sentences]")
        prompt_parts.append(f"Answer: [Exactly one of: {subcategory_list}]\n")

        prompt_parts.append("IMPORTANT:")
        prompt_parts.append("- Consider BOTH visual and audio information")
        prompt_parts.append("- Output ONLY reasoning and answer")
        prompt_parts.append(f"- Answer must be exactly one of the {num_subcategories} subcategories")

        return "\n".join(prompt_parts)

    def parse_response(self, response: str, main_class: str) -> Dict:
        """
        Parse Layer 2 model response

        Args:
            response: Raw response text from model
            main_class: Main class, used to validate subcategory range

        Returns:
            Dict containing reasoning and answer (subcategory number)
        """
        subcategories = self._get_subcategories_for_main_class(main_class)
        valid_subcategories = sorted(subcategories.keys())

        result = {
            'reasoning': None,
            'answer': None,
            'raw_response': response
        }

        # Parse reasoning and answer
        lines = response.strip().split('\n')
        reasoning_text = []
        answer_text = None

        for line in lines:
            line = line.strip()

            # Find Reasoning
            if line.lower().startswith('reasoning:'):
                reasoning_text.append(line.split(':', 1)[1].strip())
            elif reasoning_text and not line.lower().startswith('answer:'):
                reasoning_text.append(line)

            # Find Answer
            if line.lower().startswith('answer:'):
                answer_text = line.split(':', 1)[1].strip()
                break

        # Extract subcategory number
        if answer_text:
            # Remove extra characters
            answer_text = answer_text.strip('[]().,;!? ')

            # Try to extract number
            import re
            numbers = re.findall(r'\d+', answer_text)

            if numbers:
                subcategory_num = int(numbers[0])
                # Validate if in valid range
                if subcategory_num in valid_subcategories:
                    result['answer'] = subcategory_num

        result['reasoning'] = ' '.join(reasoning_text) if reasoning_text else None

        return result


if __name__ == "__main__":
    # Test Layer 2 prompt building
    print("=" * 80)
    print("LAYER 2 PROMPT BUILDER - TESTING")
    print("=" * 80)

    # Initialize
    builder = Layer2PromptBuilder()

    # Test sample transcript
    sample_transcript = """SPEAKER_01: Have you found that you can clone anything else?
SPEAKER_01: What did you find, Sam?
SPEAKER_01: You can clone plants.
SPEAKER_00: A lot of plants, again, also.
SPEAKER_00: Okay, so you get to choose one of those, and you're going to be thinking about how you can take one of those plants and clone it."""

    # Test 4 main classes
    main_classes = ['Big Idea', 'Discourse 1', 'Discourse 2', 'Discourse 3']

    for i, main_class in enumerate(main_classes, 1):
        print(f"\n{i}. TESTING {main_class.upper()}")
        print("-" * 80)

        # Text-only prompt
        text_prompt = builder.build_text_only_prompt(main_class, sample_transcript)
        print(f"Text-only prompt length: {len(text_prompt)} characters")
        print(f"First 500 chars:\n{text_prompt[:500]}...\n")

    # Test response parsing
    print("\n" + "=" * 80)
    print("RESPONSE PARSING TEST")
    print("=" * 80)

    test_cases = [
        ("Big Idea", "Reasoning: The teacher uses models to explain mechanisms.\nAnswer: Subcategory 3"),
        ("Discourse 1", "Reasoning: Teacher elicits and adapts to student ideas.\nAnswer: Subcategory 3"),
        ("Discourse 2", "Answer: Subcategory 2\nReasoning: Activity focuses on discovering ideas."),
        ("Discourse 3", "Reasoning: Teacher asks what happened.\nAnswer: Subcategory 2")
    ]

    for main_class, response in test_cases:
        print(f"\nTest: {main_class}")
        parsed = builder.parse_response(response, main_class)
        print(f"  Parsed answer: Subcategory {parsed['answer']}")
        print(f"  Reasoning: {parsed['reasoning'][:60]}..." if parsed['reasoning'] else "  Reasoning: None")

    print("\n" + "=" * 80)
    print("TESTING COMPLETE!")
    print("=" * 80)
