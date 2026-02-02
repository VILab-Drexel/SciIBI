"""
Gemini Classifier

Google Gemini API classifier implementation
- Supports text and vision_text modalities
- API key through parameter
- vision_text: video frames + text
- Uses Gemini 2.5 Pro (or 2.0 Flash as fallback)
- Supports async high-concurrency processing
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


class GeminiClassifier(BaseClassifier):
    """
    Google Gemini classifier

    Features:
    - Uses Google Gemini API (2.5 Pro or 2.0 Flash)
    - Supports text and vision_text modalities
    - No GPU required (API call)
    - Vision through inline image data
    """

    # Unified system prompt (consistent with other models)
    SYSTEM_PROMPT = "You are an expert in educational video analysis. Provide clear and concise answers."

    def __init__(self, device: str = 'cpu', api_key: str = None,
                 model_name: str = 'gemini-2.5-pro', timeout: float = 60.0,
                 max_retries: int = 5, requests_per_minute: int = 60):
        """
        Initialize Gemini classifier

        Args:
            device: Device (ignored for API models)
            api_key: Google API key (required)
            model_name: Model to use (gemini-2.5-pro, gemini-2.0-flash, etc.)
            timeout: API request timeout (seconds), default 60s
            max_retries: Maximum retry attempts, default 5
            requests_per_minute: Max requests per minute, default 60
        """
        super().__init__(model_name=f'Gemini-{model_name}', device=device)
        self.api_key = api_key
        self.gemini_model_name = model_name
        self.timeout = timeout
        self.max_retries = max_retries
        self.requests_per_minute = requests_per_minute
        self.client = None
        self.model = None
        self.rate_limiter = None
        self.usage = UsageStats()
        self.layer1_prompt_builder = Layer1PromptBuilder()
        self.layer2_prompt_builder = Layer2PromptBuilder()

    def load_model(self):
        """
        Initialize Google Gemini API client
        """
        print(f"Initializing Gemini API client with model: {self.gemini_model_name}...")

        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "google-generativeai package not found. Install with: pip install google-generativeai"
            )

        if not self.api_key:
            raise ValueError("API key is required for Gemini classifier. Pass via --api-key argument.")

        # Configure the API
        genai.configure(api_key=self.api_key)

        # Initialize the model with system instruction (consistent with other models)
        self.model = genai.GenerativeModel(
            self.gemini_model_name,
            system_instruction=self.SYSTEM_PROMPT
        )
        self.client = genai

        # Initialize Rate Limiter
        self.rate_limiter = RateLimiter(self.requests_per_minute)

        print(f"Gemini API client initialized (model={self.gemini_model_name}, max_retries={self.max_retries}, rpm={self.requests_per_minute})")

    def supports_modality(self, modality: str) -> bool:
        """
        Check if modality is supported

        Gemini supports text and vision_text
        Gemini does not support audio input in the same way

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
        Prepare vision inputs (convert numpy arrays to PIL Images, resize to 448x448)

        Processing consistent with InternVL:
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

            # Convert to RGB (ensure no alpha channel)
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')

            # Resize to 448x448 (matching InternVL)
            pil_image = pil_image.resize(
                (self.VISION_IMAGE_SIZE, self.VISION_IMAGE_SIZE),
                self.VISION_INTERPOLATION
            )

            pil_images.append(pil_image)
        return pil_images

    def _build_vision_content(self, images: List[Image.Image], text: str) -> List:
        """
        Build vision message content (images + text) for Gemini

        Args:
            images: List of PIL Images
            text: Text content

        Returns:
            List of content parts for Gemini (with temporal markers)
        """
        content = []
        num_frames = len(images)

        # Add all images with temporal markers
        for i, img in enumerate(images):
            content.append(f"[Frame {i+1}/{num_frames}]")
            content.append(img)

        # Add text
        content.append(text)

        return content

    def _generate_response(
        self,
        prompt: str,
        images: List[Image.Image] = None,
        max_tokens: int = 4096
    ) -> str:
        """
        Call Gemini API to generate response

        Args:
            prompt: Prompt text
            images: List of PIL Images (optional, for vision modality)
            max_tokens: Maximum tokens to generate

        Returns:
            Model generated text response
        """
        if self.model is None:
            raise RuntimeError("Model not initialized. Call load_model() first.")

        # Configure generation settings (consistent with other models: temperature=0.0 for deterministic output)
        generation_config = {
            "max_output_tokens": max_tokens,
            "temperature": 0.0,  # Deterministic output, consistent with other models
        }

        try:
            if images:
                # Vision+Text mode: combine images and text
                content = self._build_vision_content(images, prompt)
                response = self.model.generate_content(
                    content,
                    generation_config=generation_config
                )
            else:
                # Text-only mode
                response = self.model.generate_content(
                    prompt,
                    generation_config=generation_config
                )

            # Extract text from response - handle various response states
            return self._extract_response_text(response)

        except Exception as e:
            print(f"Gemini API error: {e}")
            raise

    def _extract_response_text(self, response) -> str:
        """
        Extract text from Gemini API response with proper error handling.

        Handles various finish_reason values:
        - 1 = STOP (normal completion)
        - 2 = MAX_TOKENS (response truncated)
        - 3 = SAFETY (blocked by safety filters)
        - 4 = RECITATION (blocked due to recitation)
        - 5 = OTHER

        Args:
            response: Gemini API response object

        Returns:
            Extracted text or error description
        """
        # Check if we have valid candidates
        if not response.candidates:
            # No candidates - check for blocking
            if hasattr(response, 'prompt_feedback') and response.prompt_feedback:
                block_reason = getattr(response.prompt_feedback, 'block_reason', 'Unknown')
                return f"Response blocked: {block_reason}"
            return "No response generated"

        candidate = response.candidates[0]
        finish_reason = getattr(candidate, 'finish_reason', None)

        # Map finish_reason values to names (handle both enum and int)
        # Google's API uses FinishReason enum: STOP=1, MAX_TOKENS=2, SAFETY=3, RECITATION=4, OTHER=5
        reason_names = {1: 'STOP', 2: 'MAX_TOKENS', 3: 'SAFETY', 4: 'RECITATION', 5: 'OTHER'}

        # Get numeric value from finish_reason (handles both enum and int)
        finish_value = None
        if finish_reason is not None:
            if hasattr(finish_reason, 'value'):
                finish_value = finish_reason.value  # Enum case
            elif hasattr(finish_reason, 'name'):
                # Try to map name to value
                name_to_value = {'STOP': 1, 'MAX_TOKENS': 2, 'SAFETY': 3, 'RECITATION': 4, 'OTHER': 5}
                finish_value = name_to_value.get(finish_reason.name, finish_reason)
            else:
                finish_value = finish_reason  # Already an int

        # Try to extract content from parts
        text_content = None
        if hasattr(candidate, 'content') and candidate.content:
            if hasattr(candidate.content, 'parts') and candidate.content.parts:
                parts = candidate.content.parts
                if parts and len(parts) > 0:
                    text_content = getattr(parts[0], 'text', None)

        # If we got text content, return it (even for non-STOP finish reasons)
        if text_content:
            return text_content

        # No content available - check finish reason for error message
        if finish_value is not None and finish_value != 1:  # 1 = STOP (normal completion)
            reason_name = reason_names.get(finish_value, f'UNKNOWN({finish_reason})')
            return f"Response incomplete: finish_reason={reason_name}"

        # Try the quick accessor as fallback (wrapped in try-except)
        try:
            if response.text:
                return response.text
        except (ValueError, AttributeError):
            pass

        return "No response generated"

    async def _generate_response_async(
        self,
        prompt: str,
        images: List[Image.Image] = None,
        max_tokens: int = 4096
    ) -> Tuple[str, bool]:
        """
        Async call to Gemini API with rate limiting and retry

        Args:
            prompt: Prompt text
            images: List of PIL Images (optional, for vision modality)
            max_tokens: Maximum tokens to generate

        Returns:
            Tuple of (response_text, success_flag)
        """
        if self.model is None:
            raise RuntimeError("Model not initialized. Call load_model() first.")

        await self.rate_limiter.acquire()

        # Configure generation settings (consistent with other models: temperature=0.0 for deterministic output)
        generation_config = {
            "max_output_tokens": max_tokens,
            "temperature": 0.0,  # Deterministic output, consistent with other models
        }

        for attempt in range(self.max_retries):
            try:
                if images:
                    content = self._build_vision_content(images, prompt)
                    response = await self.model.generate_content_async(
                        content,
                        generation_config=generation_config
                    )
                else:
                    response = await self.model.generate_content_async(
                        prompt,
                        generation_config=generation_config
                    )

                # Extract text from response using unified handler
                response_text = self._extract_response_text(response)

                # Check if it's an error response
                if response_text.startswith(("Response blocked:", "Response incomplete:", "No response generated", "Failed to extract")):
                    self.usage.add_request(success=False)
                    return response_text, False

                self.usage.add_request(success=True)
                return response_text, True

            except Exception as e:
                error_str = str(e).lower()
                # Check for rate limit or quota errors
                if 'resource_exhausted' in error_str or 'quota' in error_str or '429' in error_str:
                    wait_time = min(2 ** attempt * 2, 60)
                    self.usage.total_retries += 1
                    await asyncio.sleep(wait_time)
                # Check for service unavailable
                elif 'service_unavailable' in error_str or '503' in error_str:
                    wait_time = min(2 ** attempt, 30)
                    self.usage.total_retries += 1
                    await asyncio.sleep(wait_time)
                # Check for internal error
                elif 'internal' in error_str or '500' in error_str:
                    wait_time = min(2 ** attempt * 2, 60)
                    self.usage.total_retries += 1
                    await asyncio.sleep(wait_time)
                else:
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
        Layer 1 prediction: Main category classification

        Args:
            data: Data dictionary (needs transcript_text, optional frames)
            prompt: Layer 1 prompt

        Returns:
            Tuple of (prediction, reasoning, raw_response)
        """
        try:
            # Check for video frames
            images = None
            if 'frames' in data and data['frames'] is not None:
                images = self._prepare_vision_inputs(data['frames'])

            # Generate response (max_tokens=4096 unified across all models)
            raw_response = self._generate_response(prompt, images=images, max_tokens=4096)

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
            data: Data dictionary (optional frames)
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

            # Generate response (max_tokens=4096 unified across all models)
            raw_response = self._generate_response(prompt, images=images, max_tokens=4096)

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
        """Layer 1 prediction: Main category classification (async)"""
        try:
            # Check for video frames
            images = None
            if 'frames' in data and data['frames'] is not None:
                images = self._prepare_vision_inputs(data['frames'])

            raw_response, success = await self._generate_response_async(
                prompt, images=images, max_tokens=4096  # Unified across all models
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
        """Layer 2 prediction: Subcategory classification (async)"""
        try:
            # Check for video frames
            images = None
            if 'frames' in data and data['frames'] is not None:
                images = self._prepare_vision_inputs(data['frames'])

            raw_response, success = await self._generate_response_async(
                prompt, images=images, max_tokens=4096  # Unified across all models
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
            'api_model': 'gemini-2.5-pro-preview-06-05',
            'max_tokens': 4096,  # Gemini needs higher max_tokens
            'temperature': 0.0,
            'timeout': self.timeout,
            'max_retries': self.max_retries,
            'requests_per_minute': self.requests_per_minute,
            'vision_image_size': self.VISION_IMAGE_SIZE,
            'system_prompt': self.SYSTEM_PROMPT
        }


def test_gemini_classifier():
    """Test Gemini classifier (quick validation, no API call)"""
    print("=" * 80)
    print("GEMINI CLASSIFIER - BASIC TEST")
    print("=" * 80)

    # Initialize classifier (no real API key needed for basic test)
    classifier = GeminiClassifier(device='cpu', api_key='test-key')

    print("\n1. Testing modality support...")
    print(f"   Text-only: {classifier.supports_modality('text')}")
    print(f"   Vision+Text: {classifier.supports_modality('vision_text')}")
    print(f"   Vision+Audio: {classifier.supports_modality('vision_audio')}")

    print("\n2. API client status...")
    print("   To initialize client, run: classifier.load_model()")
    print("   Requires valid API key passed via --api-key argument")

    print("\n3. Available models...")
    print("   - gemini-2.5-pro (default, most powerful)")
    print("   - gemini-2.5-flash (faster, cheaper)")
    print("   - gemini-2.0-flash (legacy)")

    print("\n" + "=" * 80)
    print("BASIC TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    # Run basic test
    test_gemini_classifier()
