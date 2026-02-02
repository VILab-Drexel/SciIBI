"""
ChatGPT Classifier

OpenAI GPT-4o API based classifier implementation
- Supports text and vision_text modalities
- API key passed via parameter
- vision_text: video frames + text
- GPT-4o does not support audio input, so vision_audio is not supported
- Supports vision few-shot: multi-turn conversation format, each example with video frames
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


class ChatGPTClassifier(BaseClassifier):
    """
    ChatGPT-4o Classifier

    Features:
    - Uses OpenAI GPT-4o API
    - Supports text and vision_text modalities
    - No GPU required (API call)
    - Vision through base64 encoded images
    - Supports vision few-shot (multi-turn conversation format)
    """

    # Unified system prompt (consistent with local models)
    SYSTEM_PROMPT = "You are an expert in educational video analysis. Provide clear and concise answers."

    # Class-level cache for vision few-shot examples
    _vision_fewshot_examples = None
    _vision_fewshot_loader = None

    def __init__(self, device: str = 'cpu', api_key: str = None, base_url: str = None,
                 use_vision_fewshot: bool = False, timeout: float = 60.0,
                 max_retries: int = 5, requests_per_minute: int = 60):
        """
        Initialize ChatGPT classifier

        Args:
            device: Device (ignored for API models)
            api_key: OpenAI API key (required)
            base_url: Custom API endpoint (optional)
            use_vision_fewshot: Whether to use vision few-shot mode
            timeout: API request timeout in seconds, default 60
            max_retries: Maximum retry attempts, default 5
            requests_per_minute: Maximum requests per minute, default 60
        """
        super().__init__(model_name='ChatGPT-4o', device=device)
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.requests_per_minute = requests_per_minute
        self.client = None
        self.async_client = None
        self.rate_limiter = None
        self.usage = UsageStats()
        self.layer1_prompt_builder = Layer1PromptBuilder()
        self.layer2_prompt_builder = Layer2PromptBuilder()
        self.use_vision_fewshot = use_vision_fewshot

    def load_model(self):
        """
        Initialize OpenAI API client (sync and async)
        """
        print(f"Initializing ChatGPT-4o API client...")

        try:
            from openai import OpenAI, AsyncOpenAI
        except ImportError:
            raise ImportError(
                "openai package not found. Install with: pip install openai"
            )

        if not self.api_key:
            raise ValueError("API key is required for ChatGPT classifier. Pass via --api-key argument.")

        client_kwargs = {
            'api_key': self.api_key,
            'timeout': self.timeout
        }

        # Custom API endpoint
        if self.base_url:
            print(f"Using custom API endpoint: {self.base_url}")
            client_kwargs['base_url'] = self.base_url

        # Initialize sync and async clients
        self.client = OpenAI(**client_kwargs)
        self.async_client = AsyncOpenAI(**client_kwargs)

        # Initialize Rate Limiter
        self.rate_limiter = RateLimiter(self.requests_per_minute)

        print(f"ChatGPT-4o API client initialized (timeout={self.timeout}s, max_retries={self.max_retries}, rpm={self.requests_per_minute})")

        # If vision few-shot enabled, preload examples
        if self.use_vision_fewshot:
            self._load_vision_fewshot_examples()

    def _load_vision_fewshot_examples(self):
        """Load vision few-shot examples (with video frames)"""
        if ChatGPTClassifier._vision_fewshot_examples is not None:
            print("Using cached vision few-shot examples")
            return

        print("Loading vision few-shot examples with video frames...")
        from data.few_shot_loader import FewShotExampleLoader

        loader = FewShotExampleLoader()
        examples = loader.load_all_examples(include_vision=True)

        # Cache to class variable
        ChatGPTClassifier._vision_fewshot_examples = examples
        ChatGPTClassifier._vision_fewshot_loader = loader

        total = sum(len(v) for v in examples.values())
        print(f"Loaded {total} vision few-shot examples")

    def supports_modality(self, modality: str) -> bool:
        """
        Check if modality is supported

        GPT-4o supports text and vision_text
        GPT-4o does not support audio input, so vision_audio is not supported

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
        Prepare vision inputs (convert numpy array to PIL Image, unified resize to 448x448)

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

            # Convert to RGB if needed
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
        Encode PIL Image to base64 string

        High quality encoding consistent with InternVL:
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
        Build vision message content (images + text, with time markers)

        Processing consistent with InternVL/Gemini:
        - detail="high" (high precision analysis)
        - Time markers [Frame X/Y] (provide temporal information)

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
                    "detail": "high"  # High precision analysis, consistent with InternVL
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
        Call OpenAI API to generate response

        Args:
            prompt: Prompt text
            images: List of PIL Images (optional, for vision modality)
            max_tokens: Maximum tokens to generate

        Returns:
            Model generated text response
        """
        if self.client is None:
            raise RuntimeError("Client not initialized. Call load_model() first.")

        # Build message content (uniformly add system message)
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]

        if images:
            # Vision+Text mode: use content array
            content = self._build_vision_content(images, prompt)
            messages.append({"role": "user", "content": content})
        else:
            # Text-only mode
            messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model="gpt-4o",
            max_tokens=max_tokens,
            temperature=0,  # Ensure deterministic output
            messages=messages
        )

        return response.choices[0].message.content

    async def _generate_response_async(
        self,
        prompt: str,
        images: List[Image.Image] = None,
        max_tokens: int = 4096
    ) -> Tuple[str, bool]:
        """
        Async call to OpenAI API with rate limiting and retry

        Args:
            prompt: Prompt text
            images: List of PIL Images (optional, for vision modality)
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
                # Build message content (uniformly add system message)
                messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]

                if images:
                    content = self._build_vision_content(images, prompt)
                    messages.append({"role": "user", "content": content})
                else:
                    messages.append({"role": "user", "content": prompt})

                response = await self.async_client.chat.completions.create(
                    model="gpt-4o",
                    max_tokens=max_tokens,
                    temperature=0,  # Ensure deterministic output
                    messages=messages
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

    def _generate_response_with_vision_fewshot(
        self,
        prompt: str,
        test_images: List[Image.Image],
        max_tokens: int = 4096
    ) -> str:
        """
        Generate response using vision few-shot multi-turn conversation

        Format:
        - System: Task description and category definitions
        - User 1: [Example 1 images] + transcript
        - Assistant 1: Answer: Big Idea
        - User 2: [Example 2 images] + transcript
        - Assistant 2: Answer: Discourse 1
        - ...
        - User N: [Test images] + transcript + classification instructions

        Args:
            prompt: Prompt containing transcript and classification instructions
            test_images: Video frames of test sample
            max_tokens: Maximum tokens to generate

        Returns:
            Model generated text response
        """
        if self.client is None:
            raise RuntimeError("Client not initialized. Call load_model() first.")

        if ChatGPTClassifier._vision_fewshot_examples is None:
            self._load_vision_fewshot_examples()

        messages = []

        # System message with task description
        system_msg = """You are an expert in analyzing classroom teaching practices.
Classify teaching moments into ONE of these 4 categories:

1. Big Idea - Teacher explains models/mechanisms (teacher does the explaining)
2. Discourse 1 - Teacher elicits student ideas and ADAPTS instruction
3. Discourse 2 - Teacher frames activity/investigation (procedural focus)
4. Discourse 3 - Teacher presses STUDENTS to explain with evidence

Analyze both the video frames (visual context) and transcript to classify."""

        messages.append({"role": "system", "content": system_msg})

        # Add few-shot examples as conversation turns
        examples = ChatGPTClassifier._vision_fewshot_examples
        categories_order = ['Big Idea', 'Discourse 1', 'Discourse 2', 'Discourse 3']

        for category in categories_order:
            category_examples = examples.get(category, [])
            if not category_examples:
                continue

            # Use first example from each category
            ex = category_examples[0]

            # Check if example has frames
            if 'frames' not in ex or ex['frames'] is None:
                continue

            # Prepare example images (use only 2 frames: first and middle to reduce API load)
            all_frames = ex['frames']
            num_frames = len(all_frames)
            if num_frames >= 2:
                selected_frames = np.array([all_frames[0], all_frames[num_frames // 2]])
            else:
                selected_frames = all_frames
            ex_images = self._prepare_vision_inputs(selected_frames)

            # User message: images + transcript
            ex_text = f"Transcript:\n---\n{ex['transcript_text']}\n---\n\nClassify this teaching moment."
            ex_content = self._build_vision_content(ex_images, ex_text)
            messages.append({"role": "user", "content": ex_content})

            # Assistant response: answer
            messages.append({
                "role": "assistant",
                "content": f"Reasoning: {ex['description']}\nAnswer: {category}"
            })

        # Final user message: test sample
        test_content = self._build_vision_content(test_images, prompt)
        messages.append({"role": "user", "content": test_content})

        response = self.client.chat.completions.create(
            model="gpt-4o",
            max_tokens=max_tokens,
            messages=messages
        )

        return response.choices[0].message.content

    def predict_layer1(
        self,
        data: Dict,
        prompt: str
    ) -> Tuple[Optional[str], Optional[str], str]:
        """
        Layer 1 prediction: Main category classification

        Args:
            data: Data dict (must contain transcript_text, optional frames)
            prompt: Layer 1 prompt

        Returns:
            Tuple of (prediction, reasoning, raw_response)
        """
        try:
            # Check if video frames exist
            images = None
            if 'frames' in data and data['frames'] is not None:
                images = self._prepare_vision_inputs(data['frames'])

            # Select generation method - vision few-shot temporarily disabled
            # if self.use_vision_fewshot and images:
            #     # Vision few-shot mode: use multi-turn conversation
            #     # Reduce test images to 4 to avoid rate limits (first, 1/3, 2/3, last)
            #     import time
            #     if len(images) >= 4:
            #         indices = [0, len(images)//3, 2*len(images)//3, len(images)-1]
            #         reduced_images = [images[i] for i in indices]
            #     else:
            #         reduced_images = images
            #     raw_response = self._generate_response_with_vision_fewshot(
            #         prompt, reduced_images, max_tokens=1024
            #     )
            #     # Add small delay between requests to help with rate limiting
            #     time.sleep(2)
            # else:
            #     # Standard mode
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
        Layer 2 prediction: Subcategory classification

        Args:
            data: Data dict (optional frames)
            prompt: Layer 2 prompt
            layer1_prediction: Layer 1 prediction result

        Returns:
            Tuple of (subcategory, reasoning, raw_response)
        """
        try:
            # Check if video frames exist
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
        """Layer 1 prediction: Main category classification (async)"""
        try:
            # Check if video frames exist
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
        """Layer 2 prediction: Subcategory classification (async)"""
        try:
            # Check if video frames exist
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
            'api_model': 'gpt-4o',
            'max_tokens': 1024,
            'temperature': 0,
            'timeout': self.timeout,
            'max_retries': self.max_retries,
            'requests_per_minute': self.requests_per_minute,
            'vision_image_size': self.VISION_IMAGE_SIZE,
            'system_prompt': self.SYSTEM_PROMPT
        }


def test_chatgpt_classifier():
    """Test ChatGPT classifier (quick verification, no API call)"""
    print("=" * 80)
    print("CHATGPT CLASSIFIER - BASIC TEST")
    print("=" * 80)

    # Initialize classifier (no real API key needed to test basic functionality)
    classifier = ChatGPTClassifier(device='cpu', api_key='test-key', base_url=None)

    print("\n1. Testing modality support...")
    print(f"   Text-only: {classifier.supports_modality('text')}")
    print(f"   Vision+Text: {classifier.supports_modality('vision_text')}")
    print(f"   Vision+Audio: {classifier.supports_modality('vision_audio')}")

    print("\n2. API client status...")
    print("   To initialize client, run: classifier.load_model()")
    print("   Requires valid API key passed via --api-key argument")

    print("\n3. Vision few-shot mode...")
    print("   Enable with: use_vision_fewshot=True")
    print("   This uses multi-turn conversation with images from few-shot examples")

    print("\n" + "=" * 80)
    print("BASIC TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    # Run basic test
    test_chatgpt_classifier()
