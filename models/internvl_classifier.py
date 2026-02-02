"""
InternVL Classifier

Classifier implementation based on InternVL3-78B model
- Official documentation: https://huggingface.co/OpenGVLab/InternVL3-78B
- Supports text and vision+text modalities
- InternVL3 retains the same architecture as InternVL2 but with stronger multimodal perception and reasoning capabilities
- 78B model uses 4-bit quantization by default to reduce VRAM requirements (~40GB)
- Language model backend is Qwen2-72B
"""

import os
import sys
# Project root should be in PYTHONPATH

from typing import Dict, Optional, Tuple, List
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

from models.base_classifier import BaseClassifier
from prompts.layer1_prompts import Layer1PromptBuilder
from prompts.layer2_prompts import Layer2PromptBuilder


# InternVL2 Image Preprocessing
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size: int):
    """Build image transformation pipeline"""
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio: float, target_ratios: list,
                              width: int, height: int, image_size: int):
    """Find the closest aspect ratio"""
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height

    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio

    return best_ratio


def dynamic_preprocess(image: Image.Image, min_num: int = 1, max_num: int = 12,
                       image_size: int = 448, use_thumbnail: bool = False) -> List[Image.Image]:
    """InternVL2 dynamic resolution preprocessing"""
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))

    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)

    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)

    return processed_images


class InternVLClassifier(BaseClassifier):
    """
    InternVL3 Classifier

    Features:
    - Uses AutoModel (InternVL3 retains the same architecture as InternVL2)
    - Manually preprocesses images to pixel_values
    - Uses model.chat() method
    - Supports text and vision+text modalities
    - Supports multi-frame temporal modeling
    """

    def __init__(
        self,
        model_path: str = 'OpenGVLab/InternVL3-78B',
        device: str = 'auto',
        torch_dtype: torch.dtype = torch.bfloat16,
        load_in_4bit: bool = True,
        load_in_8bit: bool = False,
        cache_dir: str = None,
    ):
        """
        Initialize InternVL classifier

        Args:
            model_path: Model path (HuggingFace or local path)
            device: GPU device ('cuda', 'cuda:0', 'cuda:1', 'auto', 'cpu')
            torch_dtype: Data type (torch.bfloat16 or torch.float16)
            load_in_4bit: Whether to use 4-bit quantization
            load_in_8bit: Whether to use 8-bit quantization (enabled by default for 78B model)
            cache_dir: HuggingFace cache directory (defaults to HF_HUB_CACHE environment variable)
        """
        super().__init__(model_name='InternVL3-78B', device=device)

        self.model_path = model_path
        self.torch_dtype = torch_dtype
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        # Use explicit cache_dir or fall back to HF_HUB_CACHE environment variable
        self.cache_dir = cache_dir or os.environ.get('HF_HUB_CACHE', None)

        self.model = None
        self.tokenizer = None
        self.SYSTEM_PROMPT = "You are an expert in educational video analysis. Provide clear and concise answers."

        self.layer1_prompt_builder = Layer1PromptBuilder()
        self.layer2_prompt_builder = Layer2PromptBuilder()

        # Automatically load model
        self.load_model()

    def load_model(self):
        """
        Load InternVL3-8B model
        Uses AutoModel (InternVL3 retains the same architecture as InternVL2)
        """
        print(f"Loading InternVL model from {self.model_path}...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            cache_dir=self.cache_dir
        )

        # Prepare model loading parameters
        model_kwargs = {
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }

        # Add quantization configuration
        if self.load_in_4bit or self.load_in_8bit:
            from transformers import BitsAndBytesConfig
            if self.load_in_4bit:
                print("Using 4-bit quantization...")
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=self.torch_dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True
                )
            else:
                print("Using 8-bit quantization...")
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            model_kwargs["quantization_config"] = bnb_config
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = self.torch_dtype
            if self.device != "auto":
                model_kwargs["device_map"] = self.device
            else:
                model_kwargs["device_map"] = "auto"

        # Load model - use AutoModel (the correct class for InternVL2)
        self.model = AutoModel.from_pretrained(
            self.model_path,
            cache_dir=self.cache_dir,
            **model_kwargs
        ).eval()

        # Initialize image context token ID (required, otherwise generate will fail)
        IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.model.img_context_token_id = self.img_context_token_id

        # FIX: Patch language_model to add GenerationMixin (transformers 5.0 compatibility)
        # The warning says InternLM2ForCausalLM needs to inherit from GenerationMixin
        if not hasattr(self.model.language_model, 'generate'):
            from transformers.generation.utils import GenerationMixin
            from transformers import GenerationConfig

            self.model.language_model.__class__ = type(
                self.model.language_model.__class__.__name__,
                (self.model.language_model.__class__, GenerationMixin),
                dict(self.model.language_model.__class__.__dict__)
            )

            # Also set a default generation_config (required by GenerationMixin)
            if not hasattr(self.model.language_model, 'generation_config') or self.model.language_model.generation_config is None:
                self.model.language_model.generation_config = GenerationConfig.from_model_config(
                    self.model.language_model.config
                )

            print("Applied GenerationMixin patch to language_model")

        print(f"Model loaded successfully!")
        print(f"Device: {self.model.device}")

    def supports_modality(self, modality: str) -> bool:
        """
        Check if a specific modality is supported

        InternVL supports text and vision+text

        Args:
            modality: 'text' | 'vision_text' | 'vision_audio'

        Returns:
            True if text or vision_text, False otherwise
        """
        return modality in ['text', 'vision_text']

    def _prepare_vision_inputs(self, frames: List[Image.Image]) -> Tuple[torch.Tensor, List[int]]:
        """
        Prepare vision inputs (using InternVL2 dynamic preprocessing)

        Args:
            frames: List of PIL Images

        Returns:
            Tuple of (pixel_values tensor, num_patches_list)
        """
        transform = build_transform(input_size=448)
        all_tiles = []
        num_patches_list = []

        # Perform dynamic preprocessing for each frame
        for pil_image in frames:
            # Use InternVL2 dynamic preprocessing
            # FIX: use_thumbnail=False to avoid shape mismatch
            # FIX: max_num=1 for video frames (don't need tiling for small frames)
            tiles = dynamic_preprocess(
                pil_image,
                image_size=448,
                use_thumbnail=False,
                max_num=1
            )

            num_patches_list.append(len(tiles))

            # Apply transform to each tile
            for tile in tiles:
                processed_tile = transform(tile)
                all_tiles.append(processed_tile)

        # Stack all tiles
        pixel_values = torch.stack(all_tiles)

        # Convert to correct dtype
        if self.load_in_4bit or self.load_in_8bit:
            pixel_values = pixel_values.to(torch.float16)
        else:
            pixel_values = pixel_values.to(self.torch_dtype)

        return pixel_values, num_patches_list

    @torch.no_grad()
    def _generate_response(
        self,
        prompt: str,
        frames: List[Image.Image] = None,
        max_new_tokens: int = 4096
    ) -> str:
        """
        Generate model response
        Uses model.chat() method (InternVL2 official API)

        Args:
            prompt: Prompt text
            frames: List of PIL Images (optional, for vision modality)
            max_new_tokens: Maximum number of tokens to generate

        Returns:
            Text response generated by the model
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Unified system prompt (same as Mistral/Llama)
        system_prompt = "You are an expert in educational video analysis. Provide clear and concise answers."

        # Process images (if any)
        pixel_values = None
        num_patches_list = None

        if frames is not None and len(frames) > 0:
            # Preprocess vision inputs (pass PIL Images directly to avoid unnecessary conversions)
            pixel_values, num_patches_list = self._prepare_vision_inputs(frames)

            # Move to device
            pixel_values = pixel_values.to(self.model.device)

            # FIX: InternVL needs one <image> token per frame in the prompt
            # Without this, model.chat() only adds 1 <image> token causing shape mismatch
            num_frames = len(frames)
            image_tokens = '<image>\n' * num_frames
            prompt = image_tokens + prompt

        # Prepend system prompt to the question (InternVL chat() doesn't have system role)
        prompt = f"[System: {system_prompt}]\n\n{prompt}"

        # Generation config (unified: max_new_tokens=1024, do_sample=False, temperature=0)
        generation_config = {
            'max_new_tokens': max_new_tokens,
            'do_sample': False,
            'temperature': 0.0,
        }

        # Generate response
        try:
            # Use official chat method
            response = self.model.chat(
                tokenizer=self.tokenizer,
                pixel_values=pixel_values,
                question=prompt,
                generation_config=generation_config,
                num_patches_list=num_patches_list,
                history=None,
                return_history=False
            )

            return response.strip()

        except Exception as e:
            print(f"Error in chat(): {e}")
            import traceback
            traceback.print_exc()
            raise

    def predict_layer1(
        self,
        data: Dict,
        prompt: str
    ) -> Tuple[Optional[str], Optional[str], str]:
        """
        Layer 1 prediction: Main category classification

        Args:
            data: Data dictionary
            prompt: Layer 1 prompt

        Returns:
            Tuple of (prediction, reasoning, raw_response)
        """
        try:
            # Check for video frames
            frames = None
            if 'frames' in data and data['frames'] is not None:
                # Use all frames to preserve temporal information
                input_frames = data['frames']
                print(f"[InternVL] Using all {len(input_frames)} frames for temporal modeling")

                # Convert numpy frames to PIL Images
                frames = []
                for frame in input_frames:
                    if frame.dtype != np.uint8:
                        frame = (frame * 255).astype(np.uint8)
                    pil_image = Image.fromarray(frame)
                    frames.append(pil_image)

            # Generate response
            raw_response = self._generate_response(
                prompt,
                frames=frames,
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
            # Check for video frames
            frames = None
            if 'frames' in data and data['frames'] is not None:
                # Use all frames to preserve temporal information
                input_frames = data['frames']
                print(f"[InternVL] Using all {len(input_frames)} frames for temporal modeling")

                # Convert numpy frames to PIL Images
                frames = []
                for frame in input_frames:
                    if frame.dtype != np.uint8:
                        frame = (frame * 255).astype(np.uint8)
                    pil_image = Image.fromarray(frame)
                    frames.append(pil_image)

            # Generate response
            raw_response = self._generate_response(
                prompt,
                frames=frames,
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
            'load_in_4bit': self.load_in_4bit,
            'load_in_8bit': self.load_in_8bit,
            'system_prompt': self.SYSTEM_PROMPT
        }


def test_internvl_classifier():
    """Test InternVL classifier (basic validation)"""
    print("=" * 80)
    print("INTERNVL3-78B CLASSIFIER - BASIC TEST")
    print("=" * 80)

    # Initialize classifier
    try:
        classifier = InternVLClassifier(
            model_path='OpenGVLab/InternVL3-78B',
            device='auto',
            load_in_4bit=True  # Default for 78B (~40GB VRAM)
        )

        print("\n1. Testing modality support...")
        print(f"   Text-only: {classifier.supports_modality('text')}")
        print(f"   Vision+Text: {classifier.supports_modality('vision_text')}")
        print(f"   Vision+Audio: {classifier.supports_modality('vision_audio')}")

        print("\n2. Model successfully loaded!")
        print(f"   Model: {classifier.model_name}")
        print(f"   Device: {classifier.device}")

        print("\n3. Testing text-only generation...")
        test_prompt = "What is 2+2? Answer with just the number."
        response = classifier._generate_response(test_prompt)
        print(f"   Prompt: {test_prompt}")
        print(f"   Response: {response}")

        print("\n4. Testing vision+text generation...")
        dummy_frame = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        response_vision = classifier._generate_response("Describe this image briefly.", frames=[dummy_frame])
        print(f"   Response: {response_vision}")

        print("\n" + "=" * 80)
        print("BASIC TEST COMPLETE")
        print("=" * 80)

    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Run basic test
    test_internvl_classifier()
