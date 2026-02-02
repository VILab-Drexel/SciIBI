"""
Base Classifier - Unified Model Interface Definition

Abstract base class for all model classifiers, ensuring consistent API design
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import time


@dataclass
class ClassificationResult:
    """Unified data structure for classification results"""

    # Layer 1 results
    layer1_prediction: Optional[str] = None  # 'Big Idea' | 'Discourse 1' | 'Discourse 2' | 'Discourse 3'
    layer1_reasoning: Optional[str] = None
    layer1_raw_response: Optional[str] = None

    # Layer 2 results
    layer2_prediction: Optional[int] = None  # Subcategory number (1, 2, 3, or 4)
    layer2_reasoning: Optional[str] = None
    layer2_raw_response: Optional[str] = None

    # Metadata
    clip_name: str = None
    modality: str = None  # 'text' | 'vision_text' | 'vision_audio'
    model_name: str = None

    # Performance metrics
    layer1_inference_time: float = 0.0  # seconds
    layer2_inference_time: float = 0.0  # seconds
    total_inference_time: float = 0.0  # seconds

    # Error information
    error: Optional[str] = None
    error_layer: Optional[str] = None  # 'layer1' | 'layer2' | None

    def to_dict(self) -> Dict:
        """Convert to dictionary format (for easy saving)"""
        return {
            'clip_name': self.clip_name,
            'modality': self.modality,
            'model_name': self.model_name,
            'layer1': {
                'prediction': self.layer1_prediction,
                'reasoning': self.layer1_reasoning,
                'raw_response': self.layer1_raw_response,
                'inference_time': self.layer1_inference_time
            },
            'layer2': {
                'prediction': self.layer2_prediction,
                'reasoning': self.layer2_reasoning,
                'raw_response': self.layer2_raw_response,
                'inference_time': self.layer2_inference_time
            },
            'total_inference_time': self.total_inference_time,
            'error': self.error,
            'error_layer': self.error_layer
        }


class BaseClassifier(ABC):
    """
    Abstract base class for all model classifiers

    Unified interface design:
    - predict_layer1(): Layer 1 main category classification
    - predict_layer2(): Layer 2 subcategory classification
    - Supports 3 modalities: text, vision_text, vision_audio
    """

    def __init__(self, model_name: str, device: str = 'auto'):
        """
        Initialize classifier

        Args:
            model_name: Model name (for logging and result identification)
            device: GPU device ('cuda', 'cuda:0', 'cuda:1', 'auto', 'cpu')
                   'cuda' - use first available GPU
                   'auto' - auto-distribute across multiple GPUs
        """
        self.model_name = model_name
        self.device = device
        self.model = None  # Subclasses need to load actual model

    @abstractmethod
    def load_model(self):
        """
        Load model (implemented by subclass)

        Each model has different loading methods:
        - GPT-OSS: Load local checkpoint
        - Qwen-VL: Load Hugging Face model
        - InternVL: Load custom format
        - etc.
        """
        pass

    @abstractmethod
    def supports_modality(self, modality: str) -> bool:
        """
        Check if model supports specific modality

        Args:
            modality: 'text' | 'vision_text' | 'vision_audio'

        Returns:
            True if supported, False otherwise
        """
        pass

    @abstractmethod
    def predict_layer1(
        self,
        data: Dict,
        prompt: str
    ) -> Tuple[Optional[str], Optional[str], str]:
        """
        Layer 1 prediction: Main category classification

        Args:
            data: Data dictionary, from EducationDataLoader.load_data()
                - 'transcript_text': str (for text/vision_text)
                - 'transcript_raw': List[Dict] (raw utterances)
                - 'frames': np.ndarray (for vision_text/vision_audio)
                - 'audio': Dict (for vision_audio)
                - 'labels': Dict
                - 'clip_name': str
            prompt: Layer 1 prompt text

        Returns:
            Tuple of (prediction, reasoning, raw_response)
            - prediction: 'Big Idea' | 'Discourse 1' | 'Discourse 2' | 'Discourse 3' | None
            - reasoning: str | None
            - raw_response: str (model's complete response)
        """
        pass

    @abstractmethod
    def predict_layer2(
        self,
        data: Dict,
        prompt: str,
        layer1_prediction: str
    ) -> Tuple[Optional[int], Optional[str], str]:
        """
        Layer 2 prediction: Subcategory classification

        Args:
            data: Data dictionary (same as predict_layer1)
            prompt: Layer 2 prompt text
            layer1_prediction: Layer 1 prediction result, used to determine subcategory range

        Returns:
            Tuple of (subcategory, reasoning, raw_response)
            - subcategory: int (1, 2, 3, or 4) | None
            - reasoning: str | None
            - raw_response: str
        """
        pass

    def classify_combined(
        self,
        data: Dict,
        combined_prompt: str,
        modality: str,
        prompt_builder
    ) -> ClassificationResult:
        """
        Combined mode classification (single inference outputs both Layer 1 and Layer 2)

        Args:
            data: Data dictionary
            combined_prompt: Combined prompt (contains Layer 1 and Layer 2 definitions)
            modality: 'text' | 'vision_text' | 'vision_audio'
            prompt_builder: Layer1PromptBuilder instance (for parsing response)

        Returns:
            ClassificationResult object
        """
        result = ClassificationResult(
            clip_name=data.get('clip_name'),
            modality=modality,
            model_name=self.model_name
        )

        # Check modality support
        if not self.supports_modality(modality):
            result.error = f"Model {self.model_name} does not support modality '{modality}'"
            result.error_layer = 'layer1'
            return result

        start_time = time.time()

        try:
            # Single inference
            layer1_pred, layer1_reasoning, raw_response = self.predict_layer1(
                data, combined_prompt
            )

            # Use combined parser to parse response
            parsed = prompt_builder.parse_combined_response(raw_response)

            # Fill Layer 1 results
            result.layer1_prediction = parsed['layer1_prediction']
            result.layer1_reasoning = parsed['layer1_reasoning']
            result.layer1_raw_response = raw_response
            result.layer1_inference_time = time.time() - start_time

            # Fill Layer 2 results (from same response)
            result.layer2_prediction = parsed['layer2_prediction']
            result.layer2_reasoning = parsed['layer2_reasoning']
            result.layer2_raw_response = raw_response
            result.layer2_inference_time = 0  # No separate call

            if result.layer1_prediction is None:
                result.error = "Failed to parse Layer 1 prediction from combined response"
                result.error_layer = 'layer1'

        except Exception as e:
            result.error = str(e)
            result.error_layer = 'unknown'

        result.total_inference_time = time.time() - start_time
        return result

    def classify(
        self,
        data: Dict,
        layer1_prompt: str,
        layer2_prompt_builder_func,
        modality: str
    ) -> ClassificationResult:
        """
        Complete two-layer classification (Pipeline)

        This is the unified entry function that calls Layer 1 and Layer 2 sequentially

        Args:
            data: Data dictionary
            layer1_prompt: Layer 1 prompt
            layer2_prompt_builder_func: Layer 2 prompt builder function
                Receives (layer1_prediction, transcript_text/num_frames) parameters
            modality: 'text' | 'vision_text' | 'vision_audio'

        Returns:
            ClassificationResult object
        """
        result = ClassificationResult(
            clip_name=data.get('clip_name'),
            modality=modality,
            model_name=self.model_name
        )

        # Check modality support
        if not self.supports_modality(modality):
            result.error = f"Model {self.model_name} does not support modality '{modality}'"
            result.error_layer = 'layer1'
            return result

        start_time = time.time()

        try:
            # Layer 1 prediction
            layer1_start = time.time()
            layer1_pred, layer1_reasoning, layer1_raw = self.predict_layer1(data, layer1_prompt)
            layer1_end = time.time()

            result.layer1_prediction = layer1_pred
            result.layer1_reasoning = layer1_reasoning
            result.layer1_raw_response = layer1_raw
            result.layer1_inference_time = layer1_end - layer1_start

            # If Layer 1 fails, stop
            if layer1_pred is None:
                result.error = "Layer 1 prediction failed (returned None)"
                result.error_layer = 'layer1'
                result.total_inference_time = time.time() - start_time
                return result

            # Build Layer 2 prompt
            if modality == 'text' or modality == 'vision_text':
                layer2_prompt = layer2_prompt_builder_func(
                    layer1_pred,
                    data['transcript_text']
                )
            elif modality == 'vision_audio':
                layer2_prompt = layer2_prompt_builder_func(
                    layer1_pred,
                    num_frames=8
                )
            else:
                raise ValueError(f"Unknown modality: {modality}")

            # Layer 2 prediction
            layer2_start = time.time()
            layer2_pred, layer2_reasoning, layer2_raw = self.predict_layer2(
                data, layer2_prompt, layer1_pred
            )
            layer2_end = time.time()

            result.layer2_prediction = layer2_pred
            result.layer2_reasoning = layer2_reasoning
            result.layer2_raw_response = layer2_raw
            result.layer2_inference_time = layer2_end - layer2_start

            if layer2_pred is None:
                result.error = "Layer 2 prediction failed (returned None)"
                result.error_layer = 'layer2'

        except Exception as e:
            result.error = str(e)
            result.error_layer = 'unknown'

        result.total_inference_time = time.time() - start_time
        return result

    def get_generation_config(self) -> Dict[str, Any]:
        """
        Get model generation configuration for logging purposes.

        Subclasses should override this method to return specific generation configs, such as:
        - max_tokens / max_new_tokens
        - temperature
        - do_sample
        - quantization
        - system_prompt

        Returns:
            Dict with generation parameters
        """
        return {
            'model_name': self.model_name,
            'device': self.device
        }

    def __repr__(self):
        return f"{self.__class__.__name__}(model={self.model_name}, device={self.device})"


if __name__ == "__main__":
    print("Base Classifier Interface Defined")
    print("=" * 80)
    print("\nClassificationResult fields:")
    result = ClassificationResult()
    for key in result.__dataclass_fields__.keys():
        print(f"  - {key}")

    print("\n" + "=" * 80)
    print("BaseClassifier abstract methods:")
    print("  - load_model()")
    print("  - supports_modality(modality)")
    print("  - predict_layer1(data, prompt)")
    print("  - predict_layer2(data, prompt, layer1_prediction)")
    print("  - classify(data, layer1_prompt, layer2_prompt_builder_func, modality)")
    print("=" * 80)
