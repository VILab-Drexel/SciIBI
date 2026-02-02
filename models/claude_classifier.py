"""
Claude Classifier

Classifier implementation based on Claude Sonnet 4.5 API
- Supports text modality
- Supports custom API endpoint (reverse proxy)
- API key passed through parameter
- Includes timeout and retry mechanism to prevent hanging
- Supports async high-concurrency processing
"""

import sys
# Project root should be in PYTHONPATH

import time
import asyncio
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass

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
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_retries: int = 0

    def add_request(self, input_tokens: int, output_tokens: int, success: bool = True):
        self.total_requests += 1
        if success:
            self.successful_requests += 1
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
        else:
            self.failed_requests += 1


class ClaudeClassifier(BaseClassifier):
    """
    Claude Sonnet 4.5 Classifier

    Features:
    - Uses Claude Sonnet 4.5 API
    - Supports text-only modality
    - Supports custom API endpoint (reverse proxy)
    - No GPU required (API call)
    - Supports async high-concurrency processing
    """

    # Unified system prompt (consistent with local models)
    SYSTEM_PROMPT = "You are an expert in educational video analysis. Provide clear and concise answers."

    def __init__(self, device: str = 'cpu', api_key: str = None, base_url: str = None,
                 timeout: float = 60.0, max_retries: int = 5, requests_per_minute: int = 100):
        """
        Initialize Claude classifier

        Args:
            device: Device (ignored for API models)
            api_key: Anthropic API key (required)
            base_url: Custom API endpoint, e.g., "http://localhost:5201"
            timeout: API request timeout (seconds), default 60s
            max_retries: Maximum retry attempts, default 5
            requests_per_minute: Maximum requests per minute, default 100
        """
        super().__init__(model_name='Claude-Sonnet-4.5', device=device)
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

    def load_model(self):
        """
        Initialize Anthropic API client (sync and async)
        """
        print(f"Initializing Claude Sonnet 4.5 API client...")

        try:
            import anthropic
        except ImportError:
            raise ImportError(
                "anthropic package not found. Install with: pip install anthropic"
            )

        if not self.api_key:
            raise ValueError("API key is required for Claude classifier. Pass via --api-key argument.")

        client_kwargs = {
            'api_key': self.api_key,
            'timeout': self.timeout
        }

        # Custom API endpoint (reverse proxy)
        if self.base_url:
            print(f"Using custom API endpoint: {self.base_url}")
            client_kwargs['base_url'] = self.base_url

        # Initialize sync and async clients
        self.client = anthropic.Anthropic(**client_kwargs)
        self.async_client = anthropic.AsyncAnthropic(**client_kwargs)

        # Initialize Rate Limiter
        self.rate_limiter = RateLimiter(self.requests_per_minute)

        print(f"Claude Sonnet 4.5 API client initialized (timeout={self.timeout}s, max_retries={self.max_retries}, rpm={self.requests_per_minute})")

    def supports_modality(self, modality: str) -> bool:
        """Check if specific modality is supported"""
        return modality == 'text'

    def _generate_response(self, prompt: str, max_tokens: int = 4096) -> str:
        """
        Synchronously call Claude API to generate response, using streaming API + retry mechanism
        """
        import anthropic

        if self.client is None:
            raise RuntimeError("Client not initialized. Call load_model() first.")

        for attempt in range(self.max_retries):
            try:
                collected_text = []
                with self.client.messages.stream(
                    model="claude-sonnet-4-5-20250929",
                    max_tokens=max_tokens,
                    temperature=0.0,  # Ensure deterministic output
                    system=self.SYSTEM_PROMPT,  # Unified system prompt
                    messages=[{"role": "user", "content": prompt}]
                ) as stream:
                    for text in stream.text_stream:
                        collected_text.append(text)
                return ''.join(collected_text)

            except anthropic.RateLimitError as e:
                wait_time = min(2 ** attempt * 2, 60)
                print(f"Rate limit hit, waiting {wait_time}s (attempt {attempt + 1}/{self.max_retries})")
                time.sleep(wait_time)

            except anthropic.APIConnectionError as e:
                wait_time = min(2 ** attempt, 30)
                print(f"Connection error: {e}, retrying in {wait_time}s")
                time.sleep(wait_time)

            except anthropic.APITimeoutError as e:
                wait_time = min(2 ** attempt, 30)
                print(f"Timeout error, retrying in {wait_time}s")
                time.sleep(wait_time)

            except anthropic.InternalServerError as e:
                wait_time = min(2 ** attempt * 2, 60)
                print(f"Server error (5xx): {e}, waiting {wait_time}s")
                time.sleep(wait_time)

            except Exception as e:
                raise RuntimeError(f"API error: {e}")

        raise RuntimeError(f"Max retries ({self.max_retries}) exceeded")

    async def _generate_response_async(self, prompt: str, max_tokens: int = 4096) -> Tuple[str, bool]:
        """
        Asynchronously call Claude API to generate response, with rate limiting and retry

        Returns:
            Tuple of (response_text, success_flag)
        """
        import anthropic

        if self.async_client is None:
            raise RuntimeError("Async client not initialized. Call load_model() first.")

        await self.rate_limiter.acquire()

        for attempt in range(self.max_retries):
            try:
                collected_text = []
                async with self.async_client.messages.stream(
                    model="claude-sonnet-4-5-20250929",
                    max_tokens=max_tokens,
                    temperature=0.0,  # Ensure deterministic output
                    system=self.SYSTEM_PROMPT,  # Unified system prompt
                    messages=[{"role": "user", "content": prompt}]
                ) as stream:
                    async for text in stream.text_stream:
                        collected_text.append(text)

                result = ''.join(collected_text)
                self.usage.add_request(0, 0, success=True)  # Token count not available in streaming
                return result, True

            except anthropic.RateLimitError as e:
                wait_time = min(2 ** attempt * 2, 60)
                self.usage.total_retries += 1
                await asyncio.sleep(wait_time)

            except anthropic.APIConnectionError as e:
                wait_time = min(2 ** attempt, 30)
                self.usage.total_retries += 1
                await asyncio.sleep(wait_time)

            except anthropic.APITimeoutError as e:
                wait_time = min(2 ** attempt, 30)
                self.usage.total_retries += 1
                await asyncio.sleep(wait_time)

            except anthropic.InternalServerError as e:
                wait_time = min(2 ** attempt * 2, 60)
                self.usage.total_retries += 1
                await asyncio.sleep(wait_time)

            except Exception as e:
                self.usage.add_request(0, 0, success=False)
                return str(e), False

        self.usage.add_request(0, 0, success=False)
        return "Max retries exceeded", False

    async def classify_batch_async(
        self,
        prompts: List[str],
        concurrency: int = 20
    ) -> List[Tuple[str, bool]]:
        """
        Async batch classification with high concurrency support

        Args:
            prompts: List of prompts to classify
            concurrency: Maximum concurrent requests (default 20)

        Returns:
            List of (response_text, success_flag) tuples
        """
        semaphore = asyncio.Semaphore(concurrency)

        async def classify_with_semaphore(prompt: str) -> Tuple[str, bool]:
            async with semaphore:
                return await self._generate_response_async(prompt)

        tasks = [classify_with_semaphore(p) for p in prompts]
        return await asyncio.gather(*tasks)

    def predict_layer1(
        self,
        data: Dict,
        prompt: str
    ) -> Tuple[Optional[str], Optional[str], str]:
        """Layer 1 prediction: Main category classification (sync)"""
        try:
            raw_response = self._generate_response(prompt, max_tokens=1024)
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
        """Layer 2 prediction: Subcategory classification (sync)"""
        try:
            raw_response = self._generate_response(prompt, max_tokens=1024)
            parsed = self.layer2_prompt_builder.parse_response(raw_response, layer1_prediction)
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
            raw_response, success = await self._generate_response_async(prompt, max_tokens=1024)
            if not success:
                return None, None, f"Error: {raw_response}"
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
            raw_response, success = await self._generate_response_async(prompt, max_tokens=1024)
            if not success:
                return None, None, f"Error: {raw_response}"
            parsed = self.layer2_prompt_builder.parse_response(raw_response, layer1_prediction)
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
            'api_model': 'claude-sonnet-4-5-20250929',
            'max_tokens': 1024,
            'temperature': 0.0,
            'timeout': self.timeout,
            'max_retries': self.max_retries,
            'requests_per_minute': self.requests_per_minute,
            'system_prompt': self.SYSTEM_PROMPT
        }


def test_claude_classifier():
    """Test Claude classifier (quick validation, no API call)"""
    print("=" * 80)
    print("CLAUDE CLASSIFIER - BASIC TEST")
    print("=" * 80)

    classifier = ClaudeClassifier(device='cpu', api_key='test-key', base_url=None)

    print("\n1. Testing modality support...")
    print(f"   Text-only: {classifier.supports_modality('text')}")
    print(f"   Vision+Text: {classifier.supports_modality('vision_text')}")
    print(f"   Vision+Audio: {classifier.supports_modality('vision_audio')}")

    print("\n2. API client status...")
    print("   To initialize client, run: classifier.load_model()")
    print("   Requires valid API key passed via --api-key argument")
    print("   Optional: --base-url for custom API endpoint")

    print("\n" + "=" * 80)
    print("BASIC TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    test_claude_classifier()
