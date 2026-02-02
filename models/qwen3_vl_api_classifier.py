"""
Qwen3-VL API Classifier

DeepInfra API-based classifier using Qwen3-VL-235B-A22B-Instruct model.
- OpenAI-compatible API (uses openai Python client)
- Supports text and vision_text modalities
- No GPU required (cloud API)
- Async support for high-concurrency batch processing
"""

import sys
# Project root should be in PYTHONPATH

import base64
import io
import time
import asyncio
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
from PIL import Image

from models.base_classifier import BaseClassifier
from prompts.layer1_prompts import Layer1PromptBuilder
from prompts.layer2_prompts import Layer2PromptBuilder


class RateLimiter:
    """Token bucket rate limiter for controlling API request rate."""

    def __init__(self, requests_per_minute: int):
        self.rate = requests_per_minute / 60.0  # requests per second
        self.tokens = float(requests_per_minute)
        self.max_tokens = float(requests_per_minute)
        self.last_update = time.time()
        self._lock = asyncio.Lock()

    async def acquire(self):
        """Acquire a token, waiting if necessary."""
        async with self._lock:
            now = time.time()
            elapsed = now - self.last_update
            self.tokens = min(self.max_tokens, self.tokens + elapsed * self.rate)
            self.last_update = now

            if self.tokens < 1:
                wait_time = (1 - self.tokens) / self.rate
                await asyncio.sleep(wait_time)
                self.tokens = 0
            else:
                self.tokens -= 1


@dataclass
class UsageStats:
    """Track API usage statistics."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_retries: int = 0

    def add_request(self, success: bool = True):
        self.total_requests += 1
        if success:
            self.successful_requests += 1
        else:
            self.failed_requests += 1


class Qwen3VLAPIClassifier(BaseClassifier):
    """
    Qwen3-VL-235B API Classifier (DeepInfra)

    Features:
    - Uses DeepInfra OpenAI-compatible API
    - Model: Qwen/Qwen3-VL-235B-A22B-Instruct
    - Supports text and vision_text modalities
    - No GPU required (cloud API)
    - Async support for batch processing
    """

    # Default DeepInfra API configuration
    DEFAULT_BASE_URL = "https://api.deepinfra.com/v1/openai"
    MODEL_ID = "Qwen/Qwen3-VL-235B-A22B-Instruct"

    def __init__(self, device: str = 'cpu', api_key: str = None, base_url: str = None,
                 timeout: float = 120.0, max_retries: int = 5, requests_per_minute: int = 60):
        """
        Initialize Qwen3-VL API classifier.

        Args:
            device: Ignored for API model
            api_key: DeepInfra API key (required)
            base_url: Custom API endpoint (default: DeepInfra)
            timeout: API request timeout in seconds (default: 120s for large model)
            max_retries: Maximum retry attempts (default: 5)
            requests_per_minute: Rate limit (default: 60)
        """
        super().__init__(model_name='Qwen3-VL-235B-A22B', device=device)
        self.api_key = api_key
        self.base_url = base_url or self.DEFAULT_BASE_URL
        self.timeout = timeout
        self.max_retries = max_retries
        self.requests_per_minute = requests_per_minute
        self.client = None
        self.async_client = None
        self.rate_limiter = None
        self.usage = UsageStats()
        self.SYSTEM_PROMPT = "You are an expert in educational video analysis. Provide clear and concise answers."
        self.layer1_prompt_builder = Layer1PromptBuilder()
        self.layer2_prompt_builder = Layer2PromptBuilder()

    def load_model(self):
        """Initialize OpenAI API client for DeepInfra."""
        print(f"Initializing Qwen3-VL-235B API client...")
        print(f"Base URL: {self.base_url}")
        print(f"Model: {self.MODEL_ID}")

        try:
            from openai import OpenAI, AsyncOpenAI
        except ImportError:
            raise ImportError(
                "openai package not found. Install with: pip install openai"
            )

        if not self.api_key:
            raise ValueError("API key is required. Pass via --api-key argument.")

        client_kwargs = {
            'api_key': self.api_key,
            'base_url': self.base_url,
            'timeout': self.timeout
        }

        # Initialize sync and async clients
        self.client = OpenAI(**client_kwargs)
        self.async_client = AsyncOpenAI(**client_kwargs)

        # Initialize Rate Limiter
        self.rate_limiter = RateLimiter(self.requests_per_minute)

        print(f"Qwen3-VL API client initialized (timeout={self.timeout}s, max_retries={self.max_retries}, rpm={self.requests_per_minute})")

    def supports_modality(self, modality: str) -> bool:
        """
        Check modality support.

        Qwen3-VL supports text and vision_text.
        Does not support vision_audio (no audio input via API).

        Args:
            modality: 'text' | 'vision_text' | 'vision_audio'

        Returns:
            True if text or vision_text, False otherwise
        """
        return modality in ['text', 'vision_text']

    # Vision processing constants (unified with InternVL for fair comparison)
    VISION_IMAGE_SIZE = 448  # InternVL uses 448x448
    VISION_INTERPOLATION = Image.BICUBIC  # High-quality interpolation

    def _prepare_vision_inputs(self, frames: np.ndarray) -> List[Image.Image]:
        """
        Convert numpy frames to PIL Images (resize to 448x448).

        Consistent processing with InternVL:
        - Size: 448x448
        - Interpolation: BICUBIC

        Args:
            frames: Video frames (num_frames, H, W, 3)

        Returns:
            List of PIL Images (unified size 448x448)
        """
        pil_images = []
        for frame in frames:
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8)
            pil_image = Image.fromarray(frame)
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')

            # Resize to 448x448 (matching InternVL)
            pil_image = pil_image.resize(
                (self.VISION_IMAGE_SIZE, self.VISION_IMAGE_SIZE),
                self.VISION_INTERPOLATION
            )

            pil_images.append(pil_image)
        return pil_images

    def _encode_image_base64(self, image: Image.Image, format: str = 'JPEG', quality: int = 95) -> str:
        """
        Encode PIL Image to base64 string.

        High-quality encoding consistent with InternVL:
        - Default quality=95 (high quality)

        Args:
            image: PIL Image
            format: Image format (JPEG/PNG)
            quality: JPEG quality (1-100), default 95

        Returns:
            Base64 encoded string
        """
        buffer = io.BytesIO()
        if format.upper() == 'JPEG':
            image = image.convert('RGB')
            image.save(buffer, format='JPEG', quality=quality)
        else:
            image.save(buffer, format=format)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def _build_vision_content(self, images: List[Image.Image], text: str) -> List[Dict]:
        """
        Build vision message content (images + text) in OpenAI format with time markers.

        Consistent processing with InternVL/Gemini:
        - detail="high" (high precision analysis)
        - Time markers [Frame X/Y] (provides temporal information)

        Args:
            images: List of PIL Images
            text: Text content

        Returns:
            OpenAI message content list (with time markers)
        """
        content = []
        num_frames = len(images)

        # Add all images (base64 encoded, with time markers)
        for i, img in enumerate(images):
            # Add time marker (consistent with Gemini format)
            content.append({"type": "text", "text": f"[Frame {i+1}/{num_frames}]"})

            base64_image = self._encode_image_base64(img)
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}",
                    "detail": "high"  # High precision analysis, matching InternVL
                }
            })

        # Add text
        content.append({"type": "text", "text": text})
        return content

    def _generate_response(
        self,
        prompt: str,
        images: List[Image.Image] = None,
        max_tokens: int = 4096
    ) -> str:
        """
        Call DeepInfra API to generate response.

        Args:
            prompt: Prompt text
            images: Optional list of PIL Images for vision mode
            max_tokens: Maximum tokens to generate

        Returns:
            Model generated text response
        """
        if self.client is None:
            raise RuntimeError("Client not initialized. Call load_model() first.")

        # Build message content
        if images:
            # Vision+Text mode: use content array
            content = self._build_vision_content(images, prompt)
            messages = [{"role": "user", "content": content}]
        else:
            # Text-only mode
            messages = [{"role": "user", "content": prompt}]

        # Add system message for consistent behavior
        system_msg = "You are an expert in educational video analysis. Provide clear and concise answers."
        messages.insert(0, {"role": "system", "content": system_msg})

        response = self.client.chat.completions.create(
            model=self.MODEL_ID,
            max_tokens=max_tokens,
            messages=messages,
            temperature=0.0  # Deterministic output
        )

        return response.choices[0].message.content

    async def _generate_response_async(
        self,
        prompt: str,
        images: List[Image.Image] = None,
        max_tokens: int = 4096
    ) -> Tuple[str, bool]:
        """
        Async API call with rate limiting and retry.

        Args:
            prompt: Prompt text
            images: Optional list of PIL Images for vision mode
            max_tokens: Maximum tokens to generate

        Returns:
            Tuple of (response_text, success_flag)
        """
        import openai

        if self.async_client is None:
            raise RuntimeError("Async client not initialized. Call load_model() first.")

        await self.rate_limiter.acquire()

        for attempt in range(self.max_retries):
            try:
                # Build message content
                if images:
                    content = self._build_vision_content(images, prompt)
                    messages = [{"role": "user", "content": content}]
                else:
                    messages = [{"role": "user", "content": prompt}]

                # Add system message
                system_msg = "You are an expert in educational video analysis. Provide clear and concise answers."
                messages.insert(0, {"role": "system", "content": system_msg})

                response = await self.async_client.chat.completions.create(
                    model=self.MODEL_ID,
                    max_tokens=max_tokens,
                    messages=messages,
                    temperature=0.0
                )

                result = response.choices[0].message.content
                self.usage.add_request(success=True)
                return result, True

            except openai.RateLimitError as e:
                wait_time = min(2 ** attempt * 2, 60)
                self.usage.total_retries += 1
                await asyncio.sleep(wait_time)

            except openai.APIConnectionError as e:
                wait_time = min(2 ** attempt, 30)
                self.usage.total_retries += 1
                await asyncio.sleep(wait_time)

            except openai.APITimeoutError as e:
                wait_time = min(2 ** attempt, 30)
                self.usage.total_retries += 1
                await asyncio.sleep(wait_time)

            except openai.InternalServerError as e:
                wait_time = min(2 ** attempt * 2, 60)
                self.usage.total_retries += 1
                await asyncio.sleep(wait_time)

            except Exception as e:
                self.usage.add_request(success=False)
                return str(e), False

        self.usage.add_request(success=False)
        return "Max retries exceeded", False

    def predict_layer1(
        self,
        data: Dict,
        prompt: str
    ) -> Tuple[Optional[str], Optional[str], str]:
        """
        Layer 1 prediction: Main category classification.

        Args:
            data: Data dictionary (may contain frames for vision mode)
            prompt: Layer 1 prompt

        Returns:
            Tuple of (prediction, reasoning, raw_response)
        """
        try:
            # Check for video frames
            images = None
            if 'frames' in data and data['frames'] is not None:
                images = self._prepare_vision_inputs(data['frames'])

            # Generate response
            raw_response = self._generate_response(prompt, images=images, max_tokens=1024)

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
        Layer 2 prediction: Subcategory classification.

        Args:
            data: Data dictionary (may contain frames for vision mode)
            prompt: Layer 2 prompt
            layer1_prediction: Layer 1 prediction result

        Returns:
            Tuple of (subcategory, reasoning, raw_response)
        """
        try:
            # Check for video frames
            images = None
            if 'frames' in data and data['frames'] is not None:
                images = self._prepare_vision_inputs(data['frames'])

            # Generate response
            raw_response = self._generate_response(prompt, images=images, max_tokens=1024)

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

    async def predict_layer1_async(
        self,
        data: Dict,
        prompt: str
    ) -> Tuple[Optional[str], Optional[str], str]:
        """Layer 1 prediction: Main category classification (async)."""
        try:
            # Check for video frames
            images = None
            if 'frames' in data and data['frames'] is not None:
                images = self._prepare_vision_inputs(data['frames'])

            raw_response, success = await self._generate_response_async(
                prompt, images=images, max_tokens=1024
            )

            if not success:
                return None, None, f"Error: {raw_response}"

            # Parse response
            parsed = self.layer1_prompt_builder.parse_response(raw_response)
            prediction = parsed.get('answer')
            reasoning = parsed.get('reasoning')

            return prediction, reasoning, raw_response

        except Exception as e:
            return None, None, f"Error: {str(e)}"

    async def predict_layer2_async(
        self,
        data: Dict,
        prompt: str,
        layer1_prediction: str
    ) -> Tuple[Optional[int], Optional[str], str]:
        """Layer 2 prediction: Subcategory classification (async)."""
        try:
            # Check for video frames
            images = None
            if 'frames' in data and data['frames'] is not None:
                images = self._prepare_vision_inputs(data['frames'])

            raw_response, success = await self._generate_response_async(
                prompt, images=images, max_tokens=1024
            )

            if not success:
                return None, None, f"Error: {raw_response}"

            # Parse response
            parsed = self.layer2_prompt_builder.parse_response(
                raw_response,
                layer1_prediction
            )
            subcategory = parsed.get('answer')
            reasoning = parsed.get('reasoning')

            return subcategory, reasoning, raw_response

        except Exception as e:
            return None, None, f"Error: {str(e)}"

    def get_usage_stats(self) -> dict:
        """Get API usage statistics."""
        return {
            "total_requests": self.usage.total_requests,
            "successful_requests": self.usage.successful_requests,
            "failed_requests": self.usage.failed_requests,
            "total_retries": self.usage.total_retries
        }

    def reset_usage_stats(self):
        """Reset usage statistics."""
        self.usage = UsageStats()

    def get_generation_config(self) -> dict:
        """Return generation configuration for logging."""
        return {
            'model_name': self.model_name,
            'api_model': 'Qwen/Qwen2.5-VL-72B-Instruct',
            'max_tokens': 1024,
            'temperature': 0.0,
            'timeout': self.timeout,
            'max_retries': self.max_retries,
            'requests_per_minute': self.requests_per_minute,
            'vision_image_size': self.VISION_IMAGE_SIZE,
            'system_prompt': self.SYSTEM_PROMPT
        }


def test_qwen3_vl_api_classifier():
    """Test Qwen3-VL API classifier (basic validation, no API call)."""
    print("=" * 80)
    print("QWEN3-VL API CLASSIFIER - BASIC TEST")
    print("=" * 80)

    # Initialize classifier (no real API key for basic test)
    classifier = Qwen3VLAPIClassifier(device='cpu', api_key='test-key')

    print("\n1. Testing modality support...")
    print(f"   Text-only: {classifier.supports_modality('text')}")
    print(f"   Vision+Text: {classifier.supports_modality('vision_text')}")
    print(f"   Vision+Audio: {classifier.supports_modality('vision_audio')}")

    print("\n2. API configuration...")
    print(f"   Base URL: {classifier.base_url}")
    print(f"   Model ID: {classifier.MODEL_ID}")
    print(f"   Timeout: {classifier.timeout}s")

    print("\n3. To initialize client, run: classifier.load_model()")
    print("   Requires valid DeepInfra API key passed via --api-key argument")

    print("\n" + "=" * 80)
    print("BASIC TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    test_qwen3_vl_api_classifier()
