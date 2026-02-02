"""
Llama 3.3 70B Classifier
"""

import sys
# Project root should be in PYTHONPATH

from typing import Dict, Optional, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
from PIL import Image

from models.base_classifier import BaseClassifier
from prompts.layer1_prompts import Layer1PromptBuilder
from prompts.layer2_prompts import Layer2PromptBuilder


class Llama33Classifier(BaseClassifier):
    """
    Llama 3.3 70B Classifier

    Features:
    - Uses Llama-3.3-70B-Instruct model (unsloth version)
    - Supports text modality
    - 70B parameters (standard architecture, non-MoE)
    - Uses 4-bit quantization to save GPU memory
    - 128K token context window
    """

    def __init__(self, device: str = 'auto', use_quantization: bool = True):
        """
        Initialize Llama 3.3 70B classifier

        Args:
            device: GPU device ('cuda', 'cuda:0', 'cuda:1', 'auto', 'cpu')
            use_quantization: Whether to use 4-bit quantization (strongly recommended, default True)
        """
        super().__init__(model_name='Llama-3.3-70B', device=device)
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.use_quantization = use_quantization
        self.SYSTEM_PROMPT = "You are an expert in educational video analysis. Provide clear and concise answers."
        self.layer1_prompt_builder = Layer1PromptBuilder()
        self.layer2_prompt_builder = Layer2PromptBuilder()

        # Dynamic GPU configuration based on available devices
        import torch
        self.num_gpus = torch.cuda.device_count()
        
        if self.num_gpus >= 3:
            # 3+ GPUs available: use 3 GPUs with 45GB each
            self.max_memory = {
                0: "45GB",
                1: "45GB",
                2: "45GB",
                "cpu": "30GB"
            }
        elif self.num_gpus == 2:
            # 2 GPUs available: distribute across 2 GPUs
            self.max_memory = {
                0: "45GB",
                1: "45GB",
                "cpu": "30GB"
            }
        else:
            # Single GPU or auto: let transformers decide
            self.max_memory = None

    def load_model(self):
        """
        Load Llama 3.3 70B model

        Uses unsloth version (open-source access) and 4-bit quantization
        """
        print(f"Loading Llama 3.3 70B model on {self.device}...")

        # Use unsloth's open-source version
        model_id = "unsloth/Llama-3.3-70B-Instruct"

        if self.use_quantization:
            # Use 4-bit quantization to reduce GPU memory usage (recommended)
            from transformers import BitsAndBytesConfig

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=quantization_config,
                torch_dtype=torch.bfloat16,
                device_map="auto",  # Enable multi-GPU distribution
                max_memory=self.max_memory,  # Dynamic GPU memory limits
                attn_implementation="sdpa",  # Use SDPA attention
                trust_remote_code=True,
            )
            print(f"Model loaded with 4-bit quantization")
        else:
            # Standard loading (bfloat16) - requires more GPU memory
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",  # Enable multi-GPU distribution
                max_memory=self.max_memory,  # Dynamic GPU memory limits
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
            print(f"Model loaded with bfloat16 precision")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Try to load processor (for vision input)
        try:
            self.processor = AutoProcessor.from_pretrained(model_id)
            print(f"Processor loaded for multimodal support")
        except Exception as e:
            print(f"Warning: Could not load processor, vision mode may not work: {e}")
            self.processor = None

        print(f"Llama 3.3 70B loaded successfully")
        print(f"Device map: {self.model.hf_device_map}")

    def supports_modality(self, modality: str) -> bool:
        """
        Check if specific modality is supported

        Llama 3.3 70B only supports text

        Args:
            modality: 'text' | 'vision_text' | 'vision_audio'

        Returns:
            True if text, False otherwise
        """
        return modality == 'text'

    def _generate_response(
        self,
        prompt: str,
        max_new_tokens: int = 512
    ) -> str:
        """
        Generate model response (internal method)

        Args:
            prompt: Prompt text
            max_new_tokens: Maximum number of tokens to generate

        Returns:
            Model generated text response
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Build message format (Text-only)
        messages = [
            {
                "role": "system",
                "content": "You are an expert in educational video analysis. Provide clear and concise answers."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        # Apply chat template
        input_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Tokenize
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=8192  # Llama 3.3 supports 128K context, we use 8K to avoid issues
        )

        # Robust multi-GPU tensor placement
        if hasattr(self.model, "hf_device_map"):
            first_device = list(self.model.hf_device_map.values())[0]
        else:
            first_device = next(self.model.parameters()).device
        inputs = {k: v.to(first_device) if hasattr(v, "to") else v for k, v in inputs.items()}

        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.0,  # Deterministic output
                do_sample=False,  # Deterministic output
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decode response (only get generated part)
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],  # Skip input part
            skip_special_tokens=True
        )

        return generated_text.strip()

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
            raw_response = self._generate_response(
                prompt,
                max_new_tokens=1024
            )

            # Parse response
            parsed = self.layer1_prompt_builder.parse_response(raw_response)

            prediction = parsed.get('answer')
            reasoning = parsed.get('reasoning')

            return prediction, reasoning, raw_response

        except Exception as e:
            print(f"Error in Layer 1 prediction: {e}")
            import traceback
            traceback.print_exc()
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
            raw_response = self._generate_response(
                prompt,
                max_new_tokens=1024
            )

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
            import traceback
            traceback.print_exc()
            return None, None, f"Error: {str(e)}"

    def get_generation_config(self) -> dict:
        """Return generation configuration for logging."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'max_new_tokens': 1024,
            'temperature': 0.0,
            'do_sample': False,
            'use_quantization': self.use_quantization,
            'system_prompt': self.SYSTEM_PROMPT
        }


def test_llama33_classifier():
    """Test Llama 3.3 70B classifier (quick validation)"""
    print("=" * 80)
    print("LLAMA 3.3 70B CLASSIFIER - BASIC TEST")
    print("=" * 80)

    # Initialize classifier
    classifier = Llama33Classifier(device='auto', use_quantization=True)

    print("\n1. Testing modality support...")
    print(f"   Text-only: {classifier.supports_modality('text')}")
    print(f"   Vision+Text: {classifier.supports_modality('vision_text')}")
    print(f"   Vision+Audio: {classifier.supports_modality('vision_audio')}")

    print("\n2. Ready for model loading...")
    print("   To load model, run: classifier.load_model()")
    print("   Model size: ~27GB (4-bit quantized)")
    print("   Note: First load will download ~50 files from HuggingFace")

    print("\n" + "=" * 80)
    print("BASIC TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    # Run basic test
    test_llama33_classifier()
