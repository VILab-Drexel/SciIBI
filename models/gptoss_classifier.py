"""
GPT-OSS-20B Classifier

Classifier implementation based on OpenAI official GPT-OSS-20B model
- Official documentation: https://huggingface.co/openai/gpt-oss-20b
- Only supports text-only modality
- Uses transformers pipeline API
"""

import sys
# Project root should be in PYTHONPATH

from typing import Dict, Optional, Tuple
import torch
from transformers import pipeline

from models.base_classifier import BaseClassifier
from prompts.layer1_prompts import Layer1PromptBuilder
from prompts.layer2_prompts import Layer2PromptBuilder


class GPTOSSClassifier(BaseClassifier):
    """
    GPT-OSS-20B Classifier

    Features:
    - Uses OpenAI officially released gpt-oss-20b model
    - Only supports text-only modality
    - Uses harmony response format (chat format)
    - Approximately 16GB GPU memory requirement
    """

    def __init__(self, device: str = 'cuda:0'):
        """
        Initialize GPT-OSS classifier

        Args:
            device: GPU device ('cuda:0', 'cuda:1', 'cpu')
        """
        super().__init__(model_name='GPT-OSS-20B', device=device)
        self.pipe = None
        self.layer1_prompt_builder = Layer1PromptBuilder()
        self.layer2_prompt_builder = Layer2PromptBuilder()

    def load_model(self):
        """
        Load GPT-OSS-20B model

        Uses transformers pipeline API (officially recommended method)
        """
        print(f"Loading GPT-OSS-20B model on {self.device}...")

        model_id = "openai/gpt-oss-20b"

        # Official recommended configuration
        self.pipe = pipeline(
            "text-generation",
            model=model_id,
            torch_dtype="auto",  # Auto-select BF16/U8
            device_map=self.device if self.device.startswith('cuda') else 'auto',
        )

        print(f"GPT-OSS-20B loaded successfully on {self.device}")

    def supports_modality(self, modality: str) -> bool:
        """
        Check if specific modality is supported

        GPT-OSS-20B only supports text-only

        Args:
            modality: 'text' | 'vision_text' | 'vision_audio'

        Returns:
            True if text, False otherwise
        """
        return modality == 'text'

    # Unified system prompt (consistent with other models)
    SYSTEM_PROMPT = "You are an expert in educational video analysis. Provide clear and concise answers."

    def _generate_response(self, prompt: str, max_new_tokens: int = 512) -> str:
        """
        Generate model response (internal method)

        Args:
            prompt: Prompt text
            max_new_tokens: Maximum number of tokens to generate

        Returns:
            Model generated text response
        """
        if self.pipe is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Use chat format (harmony format) - add system message to be consistent with other models
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]

        # Generate response
        outputs = self.pipe(
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Deterministic output (better for classification tasks)
            temperature=0.0,  # No randomness
        )

        # Extract generated text
        # outputs[0]["generated_text"] is the complete conversation history
        # We need the last message (assistant's reply)
        generated_text = outputs[0]["generated_text"]

        # Find assistant's reply
        if isinstance(generated_text, list):
            # If returned as a message list
            for msg in reversed(generated_text):
                if msg.get('role') == 'assistant':
                    return msg.get('content', '')
        elif isinstance(generated_text, str):
            # If returned as a string
            return generated_text

        return str(generated_text)

    def predict_layer1(
        self,
        data: Dict,
        prompt: str
    ) -> Tuple[Optional[str], Optional[str], str]:
        """
        Layer 1 prediction: Main category classification

        Args:
            data: Data dictionary (needs to contain transcript_text)
            prompt: Layer 1 prompt

        Returns:
            Tuple of (prediction, reasoning, raw_response)
        """
        try:
            # Generate response
            raw_response = self._generate_response(prompt, max_new_tokens=1024)

            # Parse response
            parsed = self.layer1_prompt_builder.parse_response(raw_response)

            prediction = parsed.get('answer')
            reasoning = parsed.get('reasoning')

            return prediction, reasoning, raw_response

        except Exception as e:
            print(f"Error in Layer 1 prediction: {e}")
            return None, None, f"Error: {str(e)}"

    def predict_layer2(
        self,
        data: Dict,
        prompt: str,
        layer1_prediction: str
    ) -> Tuple[Optional[int], Optional[str], str]:
        """
        Layer 2 prediction: Subcategory classification

        Args:
            data: Data dictionary
            prompt: Layer 2 prompt
            layer1_prediction: Layer 1 prediction result

        Returns:
            Tuple of (subcategory, reasoning, raw_response)
        """
        try:
            # Generate response
            raw_response = self._generate_response(prompt, max_new_tokens=1024)

            # Parse response
            parsed = self.layer2_prompt_builder.parse_response(
                raw_response,
                layer1_prediction
            )

            subcategory = parsed.get('answer')
            reasoning = parsed.get('reasoning')

            return subcategory, reasoning, raw_response

        except Exception as e:
            print(f"Error in Layer 2 prediction: {e}")
            return None, None, f"Error: {str(e)}"

    def get_generation_config(self) -> dict:
        """Return generation configuration for logging."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'max_new_tokens': 1024,
            'temperature': 0.0,
            'do_sample': False,
            'system_prompt': self.SYSTEM_PROMPT
        }


def test_gptoss_classifier():
    """Test GPT-OSS classifier (quick validation)"""
    print("=" * 80)
    print("GPT-OSS CLASSIFIER - BASIC TEST")
    print("=" * 80)

    # Initialize classifier
    classifier = GPTOSSClassifier(device='cuda:0')

    print("\n1. Loading model...")
    classifier.load_model()

    print("\n2. Testing modality support...")
    print(f"   Text-only: {classifier.supports_modality('text')}")
    print(f"   Vision+Text: {classifier.supports_modality('vision_text')}")
    print(f"   Vision+Audio: {classifier.supports_modality('vision_audio')}")

    print("\n3. Testing simple generation...")
    test_prompt = "What is 2+2? Answer in one sentence."
    try:
        response = classifier._generate_response(test_prompt, max_new_tokens=50)
        print(f"   Prompt: {test_prompt}")
        print(f"   Response: {response[:100]}...")
        print("   Generation successful!")
    except Exception as e:
        print(f"   ✗ Generation failed: {e}")

    print("\n" + "=" * 80)
    print("BASIC TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    # Run basic test
    test_gptoss_classifier()
