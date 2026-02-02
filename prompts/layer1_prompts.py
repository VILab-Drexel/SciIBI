"""
Layer 1 Prompts - Main Category Classification Prompts

Prompts designed for 3 modalities:
1. Text-only: Transcript text only
2. Vision+Text: Video frames + transcript text
3. Vision+Audio: Video frames + audio

Design principles:
- Conservative prediction (avoid over-prediction)
- Clear output format (easy to parse)
- Chain-of-Thought reasoning
- Clear category definitions

Combined Mode (default):
- Single inference outputs both Layer 1 and Layer 2
- Optimized category definitions to reduce confusion
- Clear "NOT this category" guidance
"""

from typing import Dict, List
import json
import re
from pathlib import Path


class Layer1PromptBuilder:
    """Layer 1 Main Category Classification Prompt Builder - Supports Combined Mode"""

    def __init__(self, few_shot_examples_path: str = None, use_few_shot: bool = False,
                 use_cot: bool = False, include_vision: bool = False):
        """
        Args:
            few_shot_examples_path: Path to few-shot examples JSON file
            use_few_shot: Whether to use few-shot (default False for backward compatibility)
            use_cot: Whether to use Chain-of-Thought examples (includes reasoning process)
            include_vision: Whether to load video frames for vision few-shot
        """
        self.few_shot_examples = None
        self.few_shot_loader = None
        self.use_few_shot = use_few_shot
        self.use_cot = use_cot
        self.include_vision = include_vision

        # CoT mode requires loading examples (like few-shot but with reasoning)
        if use_few_shot or use_cot:
            # Dynamic import to avoid circular dependency
            import sys
            # Project root should be in PYTHONPATH
            from data.few_shot_loader import FewShotExampleLoader
            self.few_shot_loader = FewShotExampleLoader()
            self.few_shot_loader.load_all_examples(include_vision=include_vision)

        # Optimized category definitions (with NOT_this_category) - for Combined mode
        self.combined_category_definitions = {
            'Big Idea': {
                'name': 'Big Idea: Teacher explains models/mechanisms',
                'description': (
                    'The TEACHER explains scientific concepts using models that link '
                    'observable phenomena to unobservable mechanisms. The teacher is doing '
                    'the explaining, not pressing students to explain.'
                ),
                'key_indicators': [
                    'Teacher lectures about underlying mechanisms',
                    'Teacher uses models to explain "why" things happen',
                    'Teacher connects observations to invisible processes',
                    'Focus is on teacher transmission of conceptual knowledge'
                ],
                'NOT_this_category': [
                    'NOT if teacher is asking students to explain',
                    'NOT if focus is on student ideas or responses',
                    'NOT if primarily about activity procedures'
                ]
            },
            'Discourse 1': {
                'name': 'Discourse 1: Eliciting student ideas to ADAPT instruction',
                'description': (
                    'Teacher actively solicits student thinking and USES those ideas to '
                    'modify or adapt the lesson. Key: teacher listens and changes approach '
                    'based on what students say.'
                ),
                'key_indicators': [
                    'Teacher asks open questions to understand student thinking',
                    'Teacher explicitly builds on or references student responses',
                    'Evidence of adapting instruction based on student input',
                    'Teacher monitors student understanding and adjusts'
                ],
                'NOT_this_category': [
                    'NOT if teacher just gives instructions without eliciting ideas',
                    'NOT if teacher asks closed/recall questions',
                    'NOT if focus is on activity setup rather than student thinking'
                ]
            },
            'Discourse 2': {
                'name': 'Discourse 2: Framing activity/intellectual work',
                'description': (
                    'Teacher sets up or debriefs a hands-on activity by framing what '
                    'students should focus on. Typically procedural or structural guidance '
                    'about an investigation, NOT about student ideas.'
                ),
                'key_indicators': [
                    'Teacher gives instructions for an activity',
                    'Teacher frames what to observe or focus on during investigation',
                    'Emphasis on procedures, materials, or activity structure',
                    'Teacher directs attention without eliciting student thinking'
                ],
                'NOT_this_category': [
                    'NOT if teacher is adapting based on student responses',
                    'NOT if focus is on explaining scientific mechanisms',
                    'NOT if pressing students to justify with evidence'
                ]
            },
            'Discourse 3': {
                'name': 'Discourse 3: Pressing STUDENTS for explanations',
                'description': (
                    'Teacher pushes STUDENTS to construct and justify explanations with '
                    'evidence. The students are doing the explaining/reasoning, teacher is '
                    'facilitating and pressing for more.'
                ),
                'key_indicators': [
                    'Teacher asks "why" or "how" and expects student explanation',
                    'Teacher presses for evidence to support student claims',
                    'Students are constructing explanations, not just listening',
                    'Teacher challenges students to justify their reasoning'
                ],
                'NOT_this_category': [
                    'NOT if teacher does all the explaining',
                    'NOT if teacher just asks recall questions',
                    'NOT if no press for student reasoning/evidence'
                ]
            }
        }

        # Layer 2 subcategory definitions
        self.layer2_subcategories = {
            'Big Idea': {
                3: 'Explanatory model focus - uses models to explain mechanisms',
                2: 'Observable processes - describes what can be seen',
                1: 'Topic/things focus - names facts without explanation'
            },
            'Discourse 1': {
                3: 'References student ideas and adapts instruction',
                2: 'Elicits initial/unfolding understandings',
                1: 'Monitors and reteaches without deep adaptation'
            },
            'Discourse 2': {
                4: 'Model-based inquiry framing',
                3: 'Linking concepts across investigations',
                2: 'Discovering/confirming science ideas',
                1: 'Primarily procedural focus'
            },
            'Discourse 3': {
                4: 'Causal "why" explanation with evidence',
                3: 'Partial "how" explanation',
                2: '"What happened" description',
                1: 'No press for scientific explanation'
            }
        }

        # Detailed definitions for 4 main categories (original version, for backward compatibility)
        self.category_definitions = {
            'Big Idea': {
                'name': 'Big Idea: Selecting big ideas, treating them as models',
                'description': (
                    'The teacher links observable phenomena to unobservable mechanisms '
                    'through explanatory models. Focus is on using models to make sense '
                    'of the natural world and explain underlying processes.'
                ),
                'key_indicators': [
                    'Teacher discusses unobservable processes or mechanisms',
                    'Uses models to explain phenomena',
                    'Connects observations to underlying science concepts',
                    'Focuses on "why" things happen at a deeper level'
                ]
            },
            'Discourse 1': {
                'name': 'Discourse 1: Eliciting students\' ideas, using them to adapt instruction',
                'description': (
                    'The teacher actively elicits student thinking and ideas, then uses '
                    'those ideas to adapt or adjust the instruction in real-time. '
                    'Focus is on understanding and responding to student thinking.'
                ),
                'key_indicators': [
                    'Teacher asks open-ended questions to elicit student ideas',
                    'Teacher listens carefully to student responses',
                    'Teacher adapts instruction based on student input',
                    'Focus on understanding student thinking, not just correct answers'
                ]
            },
            'Discourse 2': {
                'name': 'Discourse 2: Choosing activity and framing intellectual work',
                'description': (
                    'Typically occurs during or after hands-on activities. The teacher '
                    'frames the intellectual work by focusing on evidence interpretation '
                    'and meaning-making from investigations.'
                ),
                'key_indicators': [
                    'Discussion happens during/after hands-on activities',
                    'Teacher frames what students should focus on',
                    'Emphasis on evidence and observations from investigations',
                    'Guides students on how to think about the activity'
                ]
            },
            'Discourse 3': {
                'name': 'Discourse 3: Pressing for evidence-based explanations',
                'description': (
                    'The teacher presses students to construct scientific explanations '
                    'supported by evidence and reasoning. Focus is on building coherent '
                    'explanations, not just describing observations.'
                ),
                'key_indicators': [
                    'Teacher asks students to explain "why" or "how"',
                    'Presses for evidence to support claims',
                    'Encourages reasoning and justification',
                    'Focus on building explanations, not just descriptions'
                ]
            }
        }

    def load_few_shot_examples(self, json_path: str):
        """Load few-shot examples"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.few_shot_examples = data['examples']

    def build_category_definitions_text(self) -> str:
        """Build category definitions text (for prompts)"""
        lines = []
        lines.append("CATEGORY DEFINITIONS:\n")

        for i, (category, info) in enumerate(self.category_definitions.items(), 1):
            lines.append(f"{i}. {info['name']}")
            lines.append(f"   {info['description']}")
            lines.append(f"   Key indicators:")
            for indicator in info['key_indicators']:
                lines.append(f"   - {indicator}")
            lines.append("")

        return "\n".join(lines)

    def build_text_only_prompt(
        self,
        transcript_text: str,
        include_few_shot: bool = True,
        num_examples: int = 3
    ) -> str:
        """
        Build prompt for text-only modality

        Args:
            transcript_text: Formatted transcript text
            include_few_shot: Whether to include few-shot examples
            num_examples: Number of few-shot examples

        Returns:
            Complete prompt
        """
        prompt_parts = []

        # 1. Task description
        prompt_parts.append("You are an expert in analyzing classroom teaching practices.\n")
        prompt_parts.append("TASK: Classify this classroom teaching moment into ONE category.\n")

        # 2. Category definitions
        prompt_parts.append(self.build_category_definitions_text())

        # 3. Few-shot examples (if needed)
        if include_few_shot and self.few_shot_loader:
            prompt_parts.append("EXAMPLES:")
            prompt_parts.append("---------------")
            examples = self.few_shot_loader.get_all_examples_for_layer1(num_per_category=1)
            for i, ex in enumerate(examples, 1):
                prompt_parts.append(f"\n{i}. Transcript:")
                prompt_parts.append("---")
                prompt_parts.append(ex['transcript_text'])  # Full transcript, no truncation
                prompt_parts.append("---")
                prompt_parts.append(f"Reasoning: {ex['description']}")
                prompt_parts.append(f"Answer: {ex['category']}\n")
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
        prompt_parts.append("2. Identify the main teaching discourse pattern")
        prompt_parts.append("3. Compare against the 4 category definitions")
        prompt_parts.append("4. Be CONSERVATIVE: Only select a category if you are confident")
        prompt_parts.append("5. Provide step-by-step reasoning (Chain-of-Thought)")
        prompt_parts.append("6. Select the ONE category that best matches\n")

        # 6. Output format
        prompt_parts.append("OUTPUT FORMAT:")
        prompt_parts.append("Reasoning: [Your step-by-step analysis in 2-3 sentences]")
        prompt_parts.append("Answer: [Exactly one of: Big Idea | Discourse 1 | Discourse 2 | Discourse 3]\n")

        prompt_parts.append("IMPORTANT:")
        prompt_parts.append("- Output ONLY the reasoning and answer, nothing else")
        prompt_parts.append("- Answer must be exactly one of the 4 categories")
        prompt_parts.append("- Use the exact category names as shown above")

        return "\n".join(prompt_parts)

    def build_vision_text_prompt(
        self,
        transcript_text: str,
        num_frames: int = 8,
        include_few_shot: bool = True
    ) -> str:
        """
        Build prompt for Vision+Text modality

        Args:
            transcript_text: Formatted transcript text
            num_frames: Number of video frames
            include_few_shot: Whether to include few-shot examples

        Returns:
            Complete prompt
        """
        prompt_parts = []

        # 1. Task description
        prompt_parts.append("You are an expert in analyzing classroom teaching practices.\n")
        prompt_parts.append("TASK: Classify this classroom teaching moment into ONE category.\n")

        # 2. Category definitions
        prompt_parts.append(self.build_category_definitions_text())

        # 3. Few-shot examples (if needed) - vision few-shot temporarily disabled
        # if include_few_shot and self.few_shot_examples:
        #     prompt_parts.append("EXAMPLES:")
        #     prompt_parts.append("---------------")
        #     prompt_parts.append("[Few-shot examples with images will be added here]")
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
        prompt_parts.append("   - Teacher gestures and body language")
        prompt_parts.append("   - Student engagement and participation")
        prompt_parts.append("   - Board work, materials, or demonstrations")
        prompt_parts.append("   - Classroom setup and interaction patterns")
        prompt_parts.append("2. Read the transcript for discourse content")
        prompt_parts.append("3. Combine visual and verbal information")
        prompt_parts.append("4. Identify the main teaching discourse pattern")
        prompt_parts.append("5. Be CONSERVATIVE: Only select if confident")
        prompt_parts.append("6. Provide step-by-step reasoning")
        prompt_parts.append("7. Select the ONE category that best matches\n")

        # 6. Output format
        prompt_parts.append("OUTPUT FORMAT:")
        prompt_parts.append("Reasoning: [Your analysis combining visual and verbal cues, 2-3 sentences]")
        prompt_parts.append("Answer: [Exactly one of: Big Idea | Discourse 1 | Discourse 2 | Discourse 3]\n")

        prompt_parts.append("IMPORTANT:")
        prompt_parts.append("- Consider BOTH visual and verbal information")
        prompt_parts.append("- Output ONLY reasoning and answer")
        prompt_parts.append("- Answer must be exactly one of the 4 categories")

        return "\n".join(prompt_parts)

    def build_vision_audio_prompt(
        self,
        num_frames: int = 8,
        include_few_shot: bool = True
    ) -> str:
        """
        Build prompt for Vision+Audio modality

        Note: This modality does not include transcript text, only video frames and audio

        Args:
            num_frames: Number of video frames
            include_few_shot: Whether to include few-shot examples

        Returns:
            Complete prompt
        """
        prompt_parts = []

        # 1. Task description
        prompt_parts.append("You are an expert in analyzing classroom teaching practices.\n")
        prompt_parts.append("TASK: Classify this classroom teaching moment into ONE category.\n")

        # 2. Category definitions
        prompt_parts.append(self.build_category_definitions_text())

        # 3. Few-shot examples (if needed) - vision+audio few-shot temporarily disabled
        # if include_few_shot and self.few_shot_examples:
        #     prompt_parts.append("EXAMPLES:")
        #     prompt_parts.append("---------------")
        #     prompt_parts.append("[Few-shot examples with video and audio will be added here]")
        #     prompt_parts.append("---------------\n")

        # 4. Input data description
        prompt_parts.append("INPUT:")
        prompt_parts.append(f"- Video: {num_frames} key frames from the classroom")
        prompt_parts.append("- Audio: Classroom sounds and speech\n")

        # 5. Instructions (audio-visual specific)
        prompt_parts.append("INSTRUCTIONS:")
        prompt_parts.append("1. Observe the video frames for visual cues:")
        prompt_parts.append("   - Teacher behaviors and movements")
        prompt_parts.append("   - Student participation patterns")
        prompt_parts.append("   - Classroom materials and demonstrations")
        prompt_parts.append("2. Listen to the audio for:")
        prompt_parts.append("   - Tone and emphasis in speech")
        prompt_parts.append("   - Patterns of interaction (Q&A, discussion, lecture)")
        prompt_parts.append("   - Student voice presence and engagement")
        prompt_parts.append("   - Classroom dynamics and atmosphere")
        prompt_parts.append("3. Combine visual and auditory information")
        prompt_parts.append("4. Identify the main teaching discourse pattern")
        prompt_parts.append("5. Be CONSERVATIVE: Only select if confident")
        prompt_parts.append("6. Provide step-by-step reasoning")
        prompt_parts.append("7. Select the ONE category that best matches\n")

        # 6. Output format
        prompt_parts.append("OUTPUT FORMAT:")
        prompt_parts.append("Reasoning: [Your analysis combining visual and audio cues, 2-3 sentences]")
        prompt_parts.append("Answer: [Exactly one of: Big Idea | Discourse 1 | Discourse 2 | Discourse 3]\n")

        prompt_parts.append("IMPORTANT:")
        prompt_parts.append("- Consider BOTH visual and audio information")
        prompt_parts.append("- Output ONLY reasoning and answer")
        prompt_parts.append("- Answer must be exactly one of the 4 categories")

        return "\n".join(prompt_parts)

    def parse_response(self, response: str) -> Dict:
        """
        Parse model response

        Args:
            response: Raw response text from model

        Returns:
            Dict containing reasoning and answer
        """
        result = {
            'reasoning': None,
            'answer': None,
            'raw_response': response
        }

        # Try multiple parsing strategies
        lines = response.strip().split('\n')

        reasoning_text = []
        answer_text = None

        for line in lines:
            line = line.strip()

            # Find Reasoning
            if line.lower().startswith('reasoning:'):
                reasoning_text.append(line.split(':', 1)[1].strip())
            elif reasoning_text and not line.lower().startswith('answer:'):
                # Continue multi-line reasoning text
                reasoning_text.append(line)

            # Find Answer
            if line.lower().startswith('answer:'):
                answer_text = line.split(':', 1)[1].strip()
                break

        # Normalize answer
        if answer_text:
            # Remove extra characters
            answer_text = answer_text.strip('[]().,;!? ')

            # Map to standard categories
            answer_mapping = {
                'big idea': 'Big Idea',
                'discourse 1': 'Discourse 1',
                'discourse 2': 'Discourse 2',
                'discourse 3': 'Discourse 3'
            }

            answer_lower = answer_text.lower()
            for key, value in answer_mapping.items():
                if key in answer_lower:
                    result['answer'] = value
                    break

        result['reasoning'] = ' '.join(reasoning_text) if reasoning_text else None

        return result

    # ============= Combined Mode Methods =============

    def build_combined_prompt(
        self,
        transcript_text: str,
        modality: str = 'text',
        num_frames: int = 8
    ) -> str:
        """
        Build Combined mode prompt (Layer 1 + Layer 2 output in one inference)

        Args:
            transcript_text: Formatted transcript text
            modality: 'text' | 'vision_text' | 'vision_audio'
            num_frames: Number of video frames (only used for vision modalities)

        Returns:
            Complete Combined prompt

        Note:
            If use_few_shot=True and few_shot_loader is initialized,
            one example per category will be included in the prompt.
        """
        prompt_parts = []

        # 1. Task description
        prompt_parts.append("You are an expert in analyzing classroom teaching practices.\n")
        prompt_parts.append("TASK: Classify this teaching moment into ONE main category AND one subcategory.\n")

        # 2. Layer 1 definitions (with NOT_this_category)
        prompt_parts.append("=" * 60)
        prompt_parts.append("MAIN CATEGORIES (Layer 1) - Choose ONE:")
        prompt_parts.append("=" * 60 + "\n")

        for i, (cat, info) in enumerate(self.combined_category_definitions.items(), 1):
            prompt_parts.append(f"{i}. {info['name']}")
            prompt_parts.append(f"   {info['description']}")
            prompt_parts.append("   Key indicators:")
            for indicator in info['key_indicators']:
                prompt_parts.append(f"   + {indicator}")
            prompt_parts.append("   This is NOT the category if:")
            for not_indicator in info['NOT_this_category']:
                prompt_parts.append(f"   - {not_indicator}")
            prompt_parts.append("")

        # 3. Key distinctions
        prompt_parts.append("=" * 60)
        prompt_parts.append("CRITICAL DISTINCTIONS:")
        prompt_parts.append("=" * 60)
        prompt_parts.append("* Big Idea vs Discourse 3: WHO is explaining?")
        prompt_parts.append("  - Big Idea: TEACHER explains mechanisms")
        prompt_parts.append("  - Discourse 3: STUDENTS explain (teacher presses)")
        prompt_parts.append("")
        prompt_parts.append("* Discourse 1 vs Discourse 2: Is teacher ADAPTING to student ideas?")
        prompt_parts.append("  - Discourse 1: Teacher changes approach based on student responses")
        prompt_parts.append("  - Discourse 2: Teacher gives instructions/framing (no adaptation)")
        prompt_parts.append("")

        # 3.5 Few-shot or CoT examples (if enabled)
        if (self.use_few_shot or self.use_cot) and self.few_shot_loader:
            prompt_parts.append("=" * 60)
            if self.use_cot:
                prompt_parts.append("CHAIN-OF-THOUGHT EXAMPLES (one per category):")
                prompt_parts.append("Follow this step-by-step reasoning pattern:")
            else:
                prompt_parts.append("EXAMPLES (one per category):")
            prompt_parts.append("=" * 60)
            examples = self.few_shot_loader.get_all_examples_for_layer1(num_per_category=1)
            for i, ex in enumerate(examples, 1):
                prompt_parts.append(f"\nExample {i} - {ex['category']}:")
                prompt_parts.append("Transcript:")
                prompt_parts.append("---")
                # Truncate long transcripts for combined mode to save tokens
                transcript = ex['transcript_text']
                if len(transcript) > 1500:
                    transcript = transcript[:1500] + "... [truncated]"
                prompt_parts.append(transcript)
                prompt_parts.append("---")

                if self.use_cot and ex.get('cot_reasoning'):
                    # CoT mode: Include detailed step-by-step reasoning
                    prompt_parts.append(f"Step-by-step reasoning: {ex['cot_reasoning']}")
                    prompt_parts.append(f"Layer1_Answer: {ex['category']}")
                else:
                    # Few-shot mode: Simple answer with brief description
                    prompt_parts.append(f"Layer1_Answer: {ex['category']}")
                    prompt_parts.append(f"(Reasoning: {ex['description']})")
            prompt_parts.append("\n")

        # 4. Layer 2 subcategory definitions
        prompt_parts.append("=" * 60)
        prompt_parts.append("SUBCATEGORIES (Layer 2) - Based on your Layer 1 choice:")
        prompt_parts.append("=" * 60 + "\n")

        for cat, subs in self.layer2_subcategories.items():
            prompt_parts.append(f"{cat} subcategories:")
            for num, desc in sorted(subs.items(), reverse=True):
                prompt_parts.append(f"  Subcategory {num}: {desc}")
            prompt_parts.append("")

        # 5. Input data
        prompt_parts.append("=" * 60)
        if modality == 'text':
            prompt_parts.append("TRANSCRIPT TO CLASSIFY:")
        elif modality == 'vision_text':
            prompt_parts.append(f"INPUT: {num_frames} video frames + transcript")
            prompt_parts.append("TRANSCRIPT TO CLASSIFY:")
        elif modality == 'vision_audio':
            prompt_parts.append(f"INPUT: {num_frames} video frames + audio")
            prompt_parts.append("(No transcript available - analyze from visual and audio cues)")
        prompt_parts.append("=" * 60)

        if modality != 'vision_audio':
            prompt_parts.append(transcript_text)

        prompt_parts.append("=" * 60 + "\n")

        # 6. Instructions
        prompt_parts.append("INSTRUCTIONS:")
        if modality == 'text':
            prompt_parts.append("1. Read the entire transcript carefully")
        elif modality == 'vision_text':
            prompt_parts.append("1. Observe video frames for visual teaching behaviors")
            prompt_parts.append("2. Read the transcript for discourse content")
            prompt_parts.append("3. Combine visual and verbal information")
        elif modality == 'vision_audio':
            prompt_parts.append("1. Observe video frames for visual teaching behaviors")
            prompt_parts.append("2. Listen to audio for speech patterns and interaction")
            prompt_parts.append("3. Combine visual and audio information")

        prompt_parts.append("4. Identify WHO is doing the explaining/talking (teacher vs students)")
        prompt_parts.append("5. Determine if teacher is adapting to student ideas or just giving directions")
        prompt_parts.append("6. Select the ONE main category that best fits")
        prompt_parts.append("7. Select the appropriate subcategory number")
        prompt_parts.append("")
        prompt_parts.append("IMPORTANT: You MUST choose one of the 4 categories. Do not say 'none apply'.")
        prompt_parts.append("Even for edge cases, select the closest match.\n")

        # 7. Output format
        prompt_parts.append("OUTPUT FORMAT (follow exactly):")
        prompt_parts.append("Layer1_Reasoning: [2-3 sentences explaining your main category choice]")
        prompt_parts.append("Layer1_Answer: [Big Idea | Discourse 1 | Discourse 2 | Discourse 3]")
        prompt_parts.append("Layer2_Reasoning: [1-2 sentences explaining subcategory choice]")
        prompt_parts.append("Layer2_Answer: Subcategory [number]")

        return "\n".join(prompt_parts)

    def parse_combined_response(self, response: str) -> Dict:
        """
        Parse Combined mode response (extract both Layer 1 and Layer 2)

        Args:
            response: Raw response text from model

        Returns:
            Dict containing layer1 and layer2 prediction and reasoning
        """
        result = {
            'layer1_prediction': None,
            'layer1_reasoning': None,
            'layer2_prediction': None,
            'layer2_reasoning': None,
            'raw_response': response
        }

        # Parse Layer 1 Answer
        layer1_patterns = [
            r'Layer1_Answer:\s*(Big Idea|Discourse\s*[123])',
            r'Layer\s*1\s*Answer:\s*(Big Idea|Discourse\s*[123])',
            r'Main Category:\s*(Big Idea|Discourse\s*[123])',
            r'Answer:\s*(Big Idea|Discourse\s*[123])'
        ]

        for pattern in layer1_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                pred = match.group(1).strip()
                # Normalize
                pred = re.sub(r'Discourse\s*(\d)', r'Discourse \1', pred, flags=re.IGNORECASE)
                if pred.lower() == 'big idea':
                    pred = 'Big Idea'
                elif 'discourse' in pred.lower():
                    num = re.search(r'\d', pred)
                    if num:
                        pred = f'Discourse {num.group()}'
                result['layer1_prediction'] = pred
                break

        # Parse Layer 1 Reasoning
        reasoning_patterns = [
            r'Layer1_Reasoning:\s*(.+?)(?=Layer1_Answer|Layer\s*1\s*Answer|$)',
            r'Layer\s*1\s*Reasoning:\s*(.+?)(?=Layer|Answer|$)',
            r'Reasoning:\s*(.+?)(?=Answer|$)'
        ]

        for pattern in reasoning_patterns:
            match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
            if match:
                result['layer1_reasoning'] = match.group(1).strip()[:500]
                break

        # Parse Layer 2 Answer
        layer2_patterns = [
            r'Layer2_Answer:\s*Subcategory\s*(\d)',
            r'Layer\s*2\s*Answer:\s*Subcategory\s*(\d)',
            r'Subcategory:\s*(\d)',
            r'Subcategory\s*(\d)'
        ]

        for pattern in layer2_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                result['layer2_prediction'] = int(match.group(1))
                break

        # Parse Layer 2 Reasoning
        l2_reasoning_patterns = [
            r'Layer2_Reasoning:\s*(.+?)(?=Layer2_Answer|Subcategory|$)',
            r'Layer\s*2\s*Reasoning:\s*(.+?)(?=Layer|Subcategory|$)'
        ]

        for pattern in l2_reasoning_patterns:
            match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
            if match:
                result['layer2_reasoning'] = match.group(1).strip()[:300]
                break

        return result

    # ============= V2/V3 Prompt Methods (4-Framework Classification) =============

    def build_prompt_v2(self, transcript: str) -> str:
        """
        Build concise V2 prompt for 4-framework classification (~800 words)

        Output: 4 simultaneous classifications (Discourse 1/2/3 + Big Idea)
        """
        prompt = """Analyze the classroom video transcript and classify the teacher's discourse using the four frameworks below. For each framework, identify one type only based on the first matching feature. Quote the specific teacher moves that justify your classification.

Use the following criteria:

Discourse 1: Eliciting Students' Ideas to Adapt Instruction
- Type 3: Teacher poses rich open-ended tasks/puzzling events; listens for partial or alternative ideas; uses students' language to shape instruction or pursue their reasoning.
- Type 2: Teacher elicits students' initial or unfolding hypotheses, questions, or conceptual frameworks.
- Type 1: Teacher presents information, checks whether students "get it," and reteaches through IRE or tutoring.

Discourse 2: Choosing Activity and Framing Intellectual Work
- Type 3: Teacher elicits initial conceptions, listens for partial ideas, and adapts conversations using students' reasoning.
- Type 2: Activity used to "discover" or "prove" science concepts; focus on recognizing accepted facts or patterns.
- Type 1: Focus on procedures, setup, data recording, or error/validity.

Discourse 3: Pressing Students for Evidence-Based Explanations
- Type 4: Students build full causal explanations using unobservable processes; teacher presses on what counts as evidence.
- Type 3: "How/partial why" explanations; linking data patterns to tentative causal ideas.
- Type 2: "What happened" descriptions; focus on observational summaries.
- Type 1: No real press for explanation; talk centers on reporting or verification.

Big Idea: Selecting Big Ideas / Model Focus
- Type 3: Focus on explanatory models; link unobservable mechanisms to observable phenomena.
- Type 2: Focus on observable processes or conditions without causal mechanisms.
- Type 1: Focus on topics/things, vocabulary, or identification.

Return output in the structure:
Discourse 1 Type + justification
Discourse 2 Type + justification
Discourse 3 Type + justification
Big Idea Type + justification

Here is the transcript:
"""
        prompt += f"\n{transcript}"
        return prompt

    def build_prompt_v3(self, transcript: str) -> str:
        """
        Build detailed V3 prompt with full theoretical background (~2500 words)

        Output: 4 simultaneous classifications with detailed justifications
        """
        prompt = """Analysis object: discourse between teachers and students in the classroom
Using a discourse lens, classrooms are now being viewed as working communities in which the teacher's principal task is to mediate increasingly sophisticated forms of academic conversation and activity by the students, rather than have students memorize and reproduce textbook explanations or merely expose them to activities.
Teacher moves such as eliciting students' ideas, asking students to explain their reasoning, and asking students to reflect on their current state of understanding lead to deeper engagement in the content and to sophisticated reasoning by learners who do not typically participate in the academic life of the classroom.

Purpose of the Analysis
This analysis aims to evaluate how teachers enact ambitious science teaching. We created discourse-based practices (referred to as "Discourses"), meaning patterns of instructional moves in which specific interactions (such as offering targeted feedback to students, asking a student to explain her/his thinking to others, or presenting new scientific ideas to students). Each instructional practice reflects a key dimension of how teachers design and facilitate student reasoning, scientific discourse, and model construction.

Tools

Discourse 1: Eliciting Students' Ideas to Adapt Instruction
1. Connotation
This first discourse practice initiates units of instruction. The goal is to elicit students' understandings of the puzzling event related to an important scientific idea and then to analyze students' ways of engaging with that puzzle to adapt upcoming instruction.

2. Classification criteria
Type 3: Referencing students' ideas and adapts instruction - Teacher elicits students' initial conceptions by posing rich open-ended tasks; listens for partial understandings as well as alternative conceptions; uses students' language and partial understandings to shape classroom conversations.
Type 2: Eliciting students' initial and unfolding understandings - Teachers elicit students' initial and on-going hypotheses, questions, or conceptual frameworks about a scientific idea.
Type 1: Monitoring and reteaching ideas - Teacher starts by presenting information, then monitors whether students "get it"; engages in tutoring or IRE to present correct conceptions.

Discourse 2: Choosing activity and framing intellectual work
1. Connotation
This second discourse practice supports students as they interpret evidence and connect it to scientific models or mechanisms. It typically occurs during or immediately after hands-on activities.

2. Classification criteria
Type 3: Referencing students' ideas and adapts instruction - Teacher elicits initial conceptions, listens for partial ideas, adapts conversations using students' reasoning.
Type 2: Linking concepts within and across investigations - Teacher has students "discover" science concepts or use activity as "proof of concept."
Type 1: Primarily focusing on procedure - Teacher asks about procedures, experimental setups, error, validity, recording data.

Discourse 3: Pressing Students for Evidence-Based Explanations
1. Connotation
This third discourse practice focuses on helping students construct, refine, and defend explanatory models that connect evidence to scientific principles.

2. Classification criteria
Type 4: Causal explanation - Teacher has students use unobservable events/processes to construct causal story; supports through "what" and "how/why" explanations; helps students reason about "what counts" as evidence.
Type 3: "How/partial why" explanation - Teacher asks students to hypothesize about reasons for relationships; students discuss how relationships predict system behavior.
Type 2: "What happened" explanation - Teacher asks students to describe relationships between variables or trends; focus on describing rather than explaining mechanisms.
Type 1: No press for scientific explanation - Teacher does not ask for explanations; classroom talk centers on reporting or verification.

Big Idea: Selecting Big Ideas, Treating Them as Models
1. Connotation
Big ideas mean substantive relationships between concepts in the form of scientific models that help learners understand, explain, and predict phenomena. A Big Idea connects what can be observed to unobservable scientific processes.

2. Classification criteria
Type 3: Explanatory model focus - Teacher focuses on unobservable processes and relationships among scientific concepts; links to observable phenomena to build explanatory models.
Type 2: Focus on observable processes - Teacher focuses on what is changing in a system or how conditions affect events; students examine patterns without linking to underlying causes.
Type 1: Focus on topic or "things" - Teacher selects entities for students to learn about; students describe, name, label, or identify items using vocabulary.

Return output in the structure:
Discourse 1 Type + justification
Discourse 2 Type + justification
Discourse 3 Type + justification
Big Idea Type + justification

Here is the transcript:
"""
        prompt += f"\n{transcript}"
        return prompt

    def parse_v2_v3_response(self, raw_response: str) -> Dict:
        """
        Parse V2/V3 4-framework classification response

        Handles multiple formats:
        - Format A: "## Discourse 1: ...\n**Type 1**\n**Justification:**"
        - Format B: "## Discourse 1 Type: **Type 1**"
        - Format C: "Discourse 1 Type 2: justification..."

        Returns:
            Dict with 4 framework classifications
        """
        result = {
            'discourse_1': {'type': None, 'justification': ''},
            'discourse_2': {'type': None, 'justification': ''},
            'discourse_3': {'type': None, 'justification': ''},
            'big_idea': {'type': None, 'justification': ''},
            'raw_response': raw_response
        }

        # Format A: ## Discourse 1: ... followed by **Type X** on next line
        format_a_patterns = [
            (r'##\s*Discourse\s*1[:\s][^\n]*\n\*\*Type\s*(\d)', 'discourse_1'),
            (r'##\s*Discourse\s*2[:\s][^\n]*\n\*\*Type\s*(\d)', 'discourse_2'),
            (r'##\s*Discourse\s*3[:\s][^\n]*\n\*\*Type\s*(\d)', 'discourse_3'),
            (r'##\s*Big\s*Idea[:\s][^\n]*\n\*\*Type\s*(\d)', 'big_idea'),
        ]

        format_a_matched = False
        for pattern, key in format_a_patterns:
            match = re.search(pattern, raw_response, re.IGNORECASE)
            if match:
                try:
                    result[key]['type'] = int(match.group(1))
                    format_a_matched = True
                except (ValueError, IndexError):
                    pass

        if format_a_matched:
            # Extract justifications for Format A
            just_patterns = [
                (r'##\s*Discourse\s*1[:\s].*?\*\*Justification[:\s]*\*\*(.*?)(?=##\s*Discourse|##\s*Big\s*Idea|$)', 'discourse_1'),
                (r'##\s*Discourse\s*2[:\s].*?\*\*Justification[:\s]*\*\*(.*?)(?=##\s*Discourse|##\s*Big\s*Idea|$)', 'discourse_2'),
                (r'##\s*Discourse\s*3[:\s].*?\*\*Justification[:\s]*\*\*(.*?)(?=##\s*Discourse|##\s*Big\s*Idea|$)', 'discourse_3'),
                (r'##\s*Big\s*Idea[:\s].*?\*\*Justification[:\s]*\*\*(.*?)(?=##\s*Discourse|$)', 'big_idea'),
            ]
            for pattern, key in just_patterns:
                match = re.search(pattern, raw_response, re.IGNORECASE | re.DOTALL)
                if match:
                    justification = re.sub(r'\*\*', '', match.group(1).strip())
                    result[key]['justification'] = justification[:500]
            return result

        # Format B: ## Discourse 1 Type: **Type X
        format_b_patterns = [
            (r'##?\s*Discourse\s*1\s*Type[:\s]*\*?\*?Type\s*(\d)', 'discourse_1'),
            (r'##?\s*Discourse\s*2\s*Type[:\s]*\*?\*?Type\s*(\d)', 'discourse_2'),
            (r'##?\s*Discourse\s*3\s*Type[:\s]*\*?\*?Type\s*(\d)', 'discourse_3'),
            (r'##?\s*Big\s*Idea\s*Type[:\s]*\*?\*?Type\s*(\d)', 'big_idea'),
        ]

        format_b_matched = False
        for pattern, key in format_b_patterns:
            match = re.search(pattern, raw_response, re.IGNORECASE)
            if match:
                try:
                    result[key]['type'] = int(match.group(1))
                    format_b_matched = True
                except (ValueError, IndexError):
                    pass

        if format_b_matched:
            return result

        # Format C: Discourse 1 Type X: justification (simple V2 style)
        format_c_patterns = [
            (r'Discourse\s*1[:\s]*Type\s*(\d)[:\s]*(.*?)(?=Discourse\s*2|Big\s*Idea|$)', 'discourse_1'),
            (r'Discourse\s*2[:\s]*Type\s*(\d)[:\s]*(.*?)(?=Discourse\s*3|Big\s*Idea|$)', 'discourse_2'),
            (r'Discourse\s*3[:\s]*Type\s*(\d)[:\s]*(.*?)(?=Big\s*Idea|Discourse|$)', 'discourse_3'),
            (r'Big\s*Idea[:\s]*Type\s*(\d)[:\s]*(.*?)(?=Discourse|$)', 'big_idea'),
        ]
        for pattern, key in format_c_patterns:
            match = re.search(pattern, raw_response, re.IGNORECASE | re.DOTALL)
            if match:
                try:
                    result[key]['type'] = int(match.group(1))
                    justification = re.sub(r'^[:\-\s]+', '', match.group(2).strip())
                    result[key]['justification'] = justification[:500]
                except (ValueError, IndexError):
                    pass

        return result

    def get_v2_v3_primary_classification(self, parsed_result: Dict):
        """
        Extract primary classification from V2/V3 result (highest type framework)

        Returns:
            Tuple of (category_name, type_number)
        """
        max_type = 0
        max_category = None

        category_map = {
            'discourse_1': 'Discourse 1',
            'discourse_2': 'Discourse 2',
            'discourse_3': 'Discourse 3',
            'big_idea': 'Big Idea'
        }

        for key, label in category_map.items():
            if parsed_result.get(key, {}).get('type') is not None:
                if parsed_result[key]['type'] > max_type:
                    max_type = parsed_result[key]['type']
                    max_category = label

        return max_category, max_type if max_type > 0 else None


if __name__ == "__main__":
    # Test prompt building
    print("=" * 80)
    print("LAYER 1 PROMPT BUILDER - TESTING")
    print("=" * 80)

    # Initialize
    builder = Layer1PromptBuilder()

    # Test sample transcript
    sample_transcript = """SPEAKER_01: Have you found that you can clone anything else?
SPEAKER_01: What did you find, Sam?
SPEAKER_01: You can clone plants.
SPEAKER_00: A lot of plants, again, also.
SPEAKER_00: Okay, so you get to choose one of those, and you're going to be thinking about how you can take one of those plants and clone it."""

    print("\n1. TEXT-ONLY PROMPT:")
    print("-" * 80)
    text_prompt = builder.build_text_only_prompt(sample_transcript, include_few_shot=False)
    print(text_prompt)

    print("\n\n2. VISION+TEXT PROMPT:")
    print("-" * 80)
    vision_text_prompt = builder.build_vision_text_prompt(sample_transcript, include_few_shot=False)
    print(vision_text_prompt)

    print("\n\n3. VISION+AUDIO PROMPT:")
    print("-" * 80)
    vision_audio_prompt = builder.build_vision_audio_prompt(include_few_shot=False)
    print(vision_audio_prompt)

    # Test response parsing
    print("\n\n4. RESPONSE PARSING TEST:")
    print("-" * 80)

    test_responses = [
        "Reasoning: The teacher is eliciting student ideas about cloning plants.\nAnswer: Discourse 1",
        "Reasoning: The teacher discusses unobservable processes of plant cloning.\nAnswer: Big Idea",
        "Answer: discourse 3\nReasoning: Teacher presses for explanations."
    ]

    for i, response in enumerate(test_responses, 1):
        print(f"\nTest {i}:")
        print(f"Input: {response[:60]}...")
        parsed = builder.parse_response(response)
        print(f"Parsed answer: {parsed['answer']}")
        print(f"Parsed reasoning: {parsed['reasoning'][:60]}..." if parsed['reasoning'] else "None")

    print("\n" + "=" * 80)
    print("TESTING COMPLETE!")
    print("=" * 80)
