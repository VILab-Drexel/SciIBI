"""
Batch Experiment Runner for AI + Education Project

This script runs comprehensive experiments with configurable models and batch sizes.
Designed for production-scale testing with all 65 samples.
"""

import os
import sys
# Project root should be in PYTHONPATH

import argparse
from pathlib import Path
import json
import time
import asyncio
from datetime import datetime
import numpy as np
import pandas as pd
from typing import List, Dict, Any
from sklearn.metrics import precision_recall_fscore_support

# Import model classifiers
from models.gptoss_classifier import GPTOSSClassifier
from models.mistral_classifier import MistralClassifier
from models.internvl_classifier import InternVLClassifier
from models.llama33_classifier import Llama33Classifier
from models.claude_classifier import ClaudeClassifier
from models.chatgpt_classifier import ChatGPTClassifier
from models.gemini_classifier import GeminiClassifier
from models.qwen3_vl_api_classifier import Qwen3VLAPIClassifier

# Import data and prompts
from data.data_loader import EducationDataLoader
from prompts.layer1_prompts import Layer1PromptBuilder
from prompts.layer2_prompts import Layer2PromptBuilder
# batch_classify removed - using Combined Mode only


# Model configurations - All models now use Combined Mode by default
MODEL_CONFIGS = {
    'gptoss': {
        'class': GPTOSSClassifier,
        'modalities': ['text'],
        'device': 'auto',
        'memory': '16GB',
        'description': 'GPT-OSS-20B (text-only)',
        'kwargs': {}
    },
    'mistral': {
        'class': MistralClassifier,
        'modalities': ['text'],
        'device': 'auto',
        'memory': '14GB',
        'description': 'Mistral-7B-Instruct',
        'kwargs': {'use_quantization': False}
    },
    'llama33': {
        'class': Llama33Classifier,
        'modalities': ['text'],
        'device': 'auto',
        'memory': '18GB (4-bit)',
        'description': 'Llama-3.3-70B-Instruct',
        'kwargs': {'use_quantization': True}
    },
    'internvl': {
        'class': InternVLClassifier,
        'modalities': ['text', 'vision_text'],
        'device': 'auto',
        'memory': '160GB (or 40GB with 4-bit)',
        'description': 'InternVL3-78B (text + vision, temporal modeling)',
        'kwargs': {'load_in_4bit': True, 'load_in_8bit': False}
    },
    'claude': {
        'class': ClaudeClassifier,
        'modalities': ['text'],
        'device': 'cpu',
        'memory': '0GB',
        'description': 'Claude-Sonnet-4.5 (API)',
        'kwargs': {}  # api_key and proxy passed via command line
    },
    'chatgpt': {
        'class': ChatGPTClassifier,
        'modalities': ['text', 'vision_text'],
        'device': 'cpu',
        'memory': '0GB',
        'description': 'ChatGPT-4o (OpenAI API, vision support)',
        'kwargs': {}  # api_key passed via command line
    },
    'gemini': {
        'class': GeminiClassifier,
        'modalities': ['text', 'vision_text'],
        'device': 'cpu',
        'memory': '0GB',
        'description': 'Gemini-2.5-Pro (Google API, vision support)',
        'kwargs': {}  # api_key passed via command line
    },
    'qwen3_vl_api': {
        'class': Qwen3VLAPIClassifier,
        'modalities': ['text', 'vision_text'],
        'device': 'cpu',
        'memory': '0GB',
        'description': 'Qwen3-VL-235B-A22B (DeepInfra API, vision)',
        'kwargs': {}  # api_key passed via command line
    }
}


class ExperimentRunner:
    """
    Manages batch experiments with automatic progress tracking and recovery

    Default: Combined Mode (single-pass Layer 1 + Layer 2 classification)
    """

    def __init__(self, model_name: str, modality: str, use_few_shot: bool = False,
                 use_cot: bool = False, csv_path: str = "data/discourse_data.csv",
                 api_key: str = None, base_url: str = None,
                 prompt_version: str = 'v1'):
        """
        Initialize experiment runner

        Args:
            model_name: Name of model to use
            modality: Modality to test ('text', 'vision_text', 'vision_audio')
            use_few_shot: Whether to use few-shot prompts
            use_cot: Whether to use Chain-of-Thought prompts with reasoning examples
            csv_path: Path to CSV file with sample data
            api_key: API key for Claude model
            base_url: Custom API endpoint for Claude
            prompt_version: 'v1' (original 2-layer), 'v2' (concise 4-framework), 'v3' (detailed 4-framework)
        """
        self.model_name = model_name
        self.modality = modality
        self.use_few_shot = use_few_shot
        self.use_cot = use_cot
        self.csv_path = csv_path
        self.api_key = api_key
        self.base_url = base_url
        self.prompt_version = prompt_version

        # Check model exists
        if model_name not in MODEL_CONFIGS:
            raise ValueError(f"Unknown model: {model_name}")

        self.config = MODEL_CONFIGS[model_name]

        # Check modality support
        if modality not in self.config['modalities']:
            raise ValueError(f"Model {model_name} does not support {modality}")

        # Initialize paths (configurable via environment variable)
        results_base = os.environ.get('SCIIBI_RESULTS_DIR', './results')
        self.results_dir = Path(f"{results_base}/{model_name}")
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def run_experiment(self, num_samples: int = 113):
        """
        Run full experiment with all samples

        Args:
            num_samples: Number of samples to process (default: all 65)
        """
        print("=" * 80)
        print(f"BATCH EXPERIMENT: {self.model_name.upper()}")
        print("=" * 80)
        print(f"Model: {self.config['description']}")
        print(f"Modality: {self.modality}")
        print(f"Prompt version: {self.prompt_version}")
        prompt_mode = "CoT" if self.use_cot else ("few-shot" if self.use_few_shot else "zero-shot")
        print(f"Prompt mode: {prompt_mode}")
        print(f"Target samples: {num_samples}")

        # Initialize classifier
        print("\n[1/4] Initializing classifier...")
        kwargs = self.config['kwargs'].copy()

        # Pass api_key and base_url for API-based models (Claude, ChatGPT, Gemini)
        if self.model_name in ('claude', 'chatgpt', 'gemini', 'qwen3_vl_api'):
            if not self.api_key:
                print(f"Error: --api-key is required for {self.model_name} model")
                return
            kwargs['api_key'] = self.api_key
            if self.model_name not in ('chatgpt', 'gemini'):  # ChatGPT/Gemini use official API, no base_url needed
                kwargs['base_url'] = self.base_url

        classifier = self.config['class'](
            device=self.config['device'],
            **kwargs
        )
        self.classifier = classifier  # Store for later access (e.g., generation_config)
        print(f"Classifier initialized")

        # Load model
        print("\n[2/4] Loading model...")
        try:
            classifier.load_model()
            print(f"Model loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            return

        # Load data
        print("\n[3/4] Loading data...")
        video_dir = os.environ.get('SCIIBI_VIDEO_DIR', './data/clips')
        transcript_dir = os.environ.get('SCIIBI_TRANSCRIPT_DIR', './data/transcripts')
        data_loader = EducationDataLoader(
            csv_path=self.csv_path,
            video_dir=video_dir,
            transcript_dir=transcript_dir
        )

        # Enable vision few-shot when using vision_text modality with few-shot or cot
        include_vision = (self.modality == 'vision_text' and (self.use_few_shot or self.use_cot))
        layer1_builder = Layer1PromptBuilder(
            use_few_shot=self.use_few_shot,
            use_cot=self.use_cot,
            include_vision=include_vision
        )
        layer2_builder = Layer2PromptBuilder(use_few_shot=self.use_few_shot)

        # Get clips to process
        all_clips = data_loader.get_clip_names()[:num_samples]

        print(f"Total clips: {len(all_clips)}")

        if not all_clips:
            print("\nNo samples to process!")
            return

        # Run classification
        print("\n[4/4] Running classification...")
        start_time = time.time()

        try:
            if self.prompt_version in ('v2', 'v3'):
                # V2/V3 4-framework classification mode
                print(f"Using {self.prompt_version.upper()} mode (4-framework simultaneous classification)")
                all_results = self._run_v2_v3_classification(
                    classifier=classifier,
                    data_loader=data_loader,
                    layer1_builder=layer1_builder,
                    clip_names=all_clips,
                    verbose=True
                )
            else:
                # Combined mode (DEFAULT for v1): single call for both layers
                # Check if classifier supports async (Claude, ChatGPT)
                has_async = hasattr(classifier, '_generate_response_async')

                # Enable async for API models with reliable async support
                # Note: Gemini uses sync mode for better error handling
                async_models = ('claude', 'chatgpt', 'qwen3_vl_api')

                if has_async and self.model_name in async_models:
                    # Use different concurrency levels for different APIs
                    if self.model_name == 'claude':
                        concurrency = 20  # Claude has higher rate limits
                    else:
                        concurrency = 5  # OpenAI has stricter limits
                    print(f"Using ASYNC COMBINED mode (high-concurrency parallel processing, concurrency={concurrency})")
                    all_results = self._run_combined_classification_async(
                        classifier=classifier,
                        data_loader=data_loader,
                        layer1_builder=layer1_builder,
                        clip_names=all_clips,
                        concurrency=concurrency,
                        verbose=True
                    )
                else:
                    print("Using COMBINED mode (optimized single-pass classification)")
                    all_results = self._run_combined_classification(
                        classifier=classifier,
                        data_loader=data_loader,
                        layer1_builder=layer1_builder,
                        clip_names=all_clips,
                        verbose=True
                    )
            total_time = time.time() - start_time

        except KeyboardInterrupt:
            print("\nExperiment interrupted!")
            return
        except Exception as e:
            print(f"Error during classification: {e}")
            import traceback
            traceback.print_exc()
            return

        # Final summary
        print("\n" + "=" * 80)
        print("EXPERIMENT COMPLETE")
        print("=" * 80)

        # Calculate statistics
        successful_results = [r for r in all_results if r.error is None]
        failed_results = [r for r in all_results if r.error is not None]

        print(f"Total processed: {len(all_results)}")
        print(f"Successful: {len(successful_results)} ({len(successful_results)/len(all_results)*100:.1f}%)")
        print(f"Failed: {len(failed_results)} ({len(failed_results)/len(all_results)*100:.1f}%)")

        print(f"\nTiming Statistics:")
        print(f"Total time: {total_time:.2f}s")
        print(f"Avg time per sample: {total_time/len(all_results):.2f}s")

        # Calculate accuracy
        print("\n" + "-" * 80)
        print("ACCURACY EVALUATION")
        print("-" * 80)
        accuracy_metrics = self.calculate_accuracy(all_results)

        if 'error' in accuracy_metrics:
            print(f"Warning: {accuracy_metrics['error']}")
        elif 'layer1_accuracy' in accuracy_metrics:
            print(f"\nLayer 1 Accuracy: {accuracy_metrics['layer1_accuracy']*100:.2f}%")
            print(f"  Macro F1: {accuracy_metrics.get('macro_f1', 0)*100:.2f}%")
            print(f"  Macro Precision: {accuracy_metrics.get('macro_precision', 0)*100:.2f}%")
            print(f"  Macro Recall: {accuracy_metrics.get('macro_recall', 0)*100:.2f}%")
            print(f"  Valid predictions: {accuracy_metrics['valid_predictions']}/{accuracy_metrics['total_samples']}")
            print(f"  Correct: {accuracy_metrics['correct_predictions']}")
            print(f"  Null/Failed: {accuracy_metrics['null_predictions']}")

            # Multilabel matching stats
            ml_stats = accuracy_metrics.get('multilabel_stats', {})
            if ml_stats and ml_stats.get('total_multilabel_samples', 0) > 0:
                print(f"\nMultilabel Matching:")
                print(f"  Multilabel samples: {ml_stats['total_multilabel_samples']}")
                print(f"  Matched by primary label: {ml_stats['matched_by_primary']}")
                print(f"  Matched by alternative label: {ml_stats['matched_by_alternative']}")
                print(f"  Unmatched: {ml_stats['unmatched']}")

            print("\nPer-Class Accuracy:")
            for cat in ['Big Idea', 'Discourse 1', 'Discourse 2', 'Discourse 3']:
                if cat in accuracy_metrics.get('per_class_accuracy', {}):
                    pc = accuracy_metrics['per_class_accuracy'][cat]
                    print(f"  {cat}: {pc['correct']}/{pc['total']} = {pc['accuracy']*100:.1f}%")

            print("\nConfusion Matrix (Row=GT, Col=Pred):")
            categories = ['Big Idea', 'Discourse 1', 'Discourse 2', 'Discourse 3']
            header = f"{'GT \\\\ Pred':15}"
            for cat in categories:
                header += f"{cat:15}"
            print(header)

            cm = accuracy_metrics.get('confusion_matrix', {})
            for gt_cat in categories:
                row = f"{gt_cat:15}"
                for pred_cat in categories:
                    val = cm.get(gt_cat, {}).get(pred_cat, 0)
                    row += f"{val:15}"
                print(row)

        # Save final results with accuracy
        self.save_results(all_results, is_partial=False, accuracy_metrics=accuracy_metrics)

        # Clean up any old partial files
        partial_files = list(self.results_dir.glob(f"experiment_{self.modality}_partial_*.json"))
        for partial_file in partial_files:
            partial_file.unlink(missing_ok=True)
        if partial_files:
            print(f"\nCleaned up {len(partial_files)} partial result file(s)")

    def _run_combined_classification(
        self,
        classifier,
        data_loader,
        layer1_builder,
        clip_names: List[str],
        verbose: bool = True
    ) -> List:
        """
        Run combined classification (single call for both Layer 1 and Layer 2)

        Uses the universal combined prompt approach for ALL models.

        Args:
            classifier: Any BaseClassifier instance
            data_loader: EducationDataLoader instance
            layer1_builder: Layer1PromptBuilder instance (with combined methods)
            clip_names: List of clip names to process
            verbose: Print progress

        Returns:
            List of ClassificationResult objects
        """
        from models.base_classifier import ClassificationResult

        results = []

        for i, clip_name in enumerate(clip_names, 1):
            if verbose:
                print(f"[{i}/{len(clip_names)}] Processing: {clip_name}")

            try:
                # Load data
                data = data_loader.load_data(clip_name, modality=self.modality)

                # Build combined prompt
                transcript_text = data.get('transcript_text', '')
                combined_prompt = layer1_builder.build_combined_prompt(
                    transcript_text=transcript_text,
                    modality=self.modality,
                    num_frames=8
                )

                # Run combined classification using base classifier method
                result = classifier.classify_combined(
                    data=data,
                    combined_prompt=combined_prompt,
                    modality=self.modality,
                    prompt_builder=layer1_builder
                )

                results.append(result)

                if verbose:
                    print(f"  Layer 1: {result.layer1_prediction}")
                    print(f"  Layer 2: Subcategory {result.layer2_prediction}")
                    print(f"  Time: {result.total_inference_time:.2f}s")
                    if result.error:
                        print(f"  Warning: {result.error}")

            except Exception as e:
                if verbose:
                    print(f"  Error: {e}")

                error_result = ClassificationResult(
                    clip_name=clip_name,
                    modality=self.modality,
                    model_name=classifier.model_name,
                    error=str(e),
                    error_layer='preprocessing'
                )
                results.append(error_result)

        return results

    def _run_combined_classification_async(
        self,
        classifier,
        data_loader,
        layer1_builder,
        clip_names: List[str],
        concurrency: int = 20,
        verbose: bool = True
    ) -> List:
        """
        Run combined classification with async high-concurrency (for Claude API)

        This method uses asyncio to run multiple API calls in parallel,
        significantly speeding up batch processing.

        Args:
            classifier: ClaudeClassifier with async support
            data_loader: EducationDataLoader instance
            layer1_builder: Layer1PromptBuilder instance
            clip_names: List of clip names to process
            concurrency: Maximum concurrent requests (default 20)
            verbose: Print progress

        Returns:
            List of ClassificationResult objects
        """
        from models.base_classifier import ClassificationResult

        print(f"[ASYNC MODE] Concurrency: {concurrency}, Total samples: {len(clip_names)}")

        # Phase 1: Prepare all prompts and data
        if verbose:
            print("Phase 1: Loading data and building prompts...")

        prepared_data = []
        for i, clip_name in enumerate(clip_names):
            try:
                data = data_loader.load_data(clip_name, modality=self.modality)
                transcript_text = data.get('transcript_text', '')
                combined_prompt = layer1_builder.build_combined_prompt(
                    transcript_text=transcript_text,
                    modality=self.modality,
                    num_frames=8
                )
                prepared_data.append({
                    'clip_name': clip_name,
                    'data': data,
                    'prompt': combined_prompt,
                    'error': None
                })
            except Exception as e:
                prepared_data.append({
                    'clip_name': clip_name,
                    'data': None,
                    'prompt': None,
                    'error': str(e)
                })

        if verbose:
            print(f"  Prepared {len([p for p in prepared_data if p['error'] is None])} prompts")

        # Phase 2: Run async batch classification
        if verbose:
            print("Phase 2: Running async batch classification...")

        async def process_all():
            semaphore = asyncio.Semaphore(concurrency)
            results = []
            completed = [0]  # Use list to allow mutation in nested function

            async def process_one(item, idx):
                async with semaphore:
                    clip_name = item['clip_name']

                    if item['error']:
                        return ClassificationResult(
                            clip_name=clip_name,
                            modality=self.modality,
                            model_name=classifier.model_name,
                            error=item['error'],
                            error_layer='preprocessing'
                        )

                    start_time = time.time()
                    try:
                        # Get async response
                        raw_response, success = await classifier._generate_response_async(
                            item['prompt'], max_tokens=1024
                        )

                        if not success:
                            return ClassificationResult(
                                clip_name=clip_name,
                                modality=self.modality,
                                model_name=classifier.model_name,
                                error=f"API error: {raw_response}",
                                error_layer='layer1'
                            )

                        # Parse response
                        parsed = layer1_builder.parse_combined_response(raw_response)
                        inference_time = time.time() - start_time

                        result = ClassificationResult(
                            clip_name=clip_name,
                            modality=self.modality,
                            model_name=classifier.model_name,
                            layer1_prediction=parsed.get('layer1_prediction'),
                            layer1_reasoning=parsed.get('layer1_reasoning'),
                            layer1_raw_response=raw_response,
                            layer2_prediction=parsed.get('layer2_prediction'),
                            layer2_reasoning=parsed.get('layer2_reasoning'),
                            layer2_raw_response="",
                            total_inference_time=inference_time
                        )

                        completed[0] += 1
                        if verbose and completed[0] % 10 == 0:
                            print(f"  Progress: {completed[0]}/{len(clip_names)} completed")

                        return result

                    except Exception as e:
                        return ClassificationResult(
                            clip_name=clip_name,
                            modality=self.modality,
                            model_name=classifier.model_name,
                            error=str(e),
                            error_layer='classification'
                        )

            tasks = [process_one(item, i) for i, item in enumerate(prepared_data)]
            results = await asyncio.gather(*tasks)
            return results

        # Run async event loop
        results = asyncio.run(process_all())

        if verbose:
            print(f"  Completed all {len(results)} samples")

        return results

    def _run_v2_v3_classification(
        self,
        classifier,
        data_loader,
        layer1_builder,
        clip_names: List[str],
        verbose: bool = True
    ) -> List:
        """
        Run V2/V3 4-framework classification

        V2: Concise prompt (~800 words)
        V3: Detailed theoretical prompt (~2500 words)
        Both output 4 simultaneous classifications: Discourse 1/2/3, Big Idea

        Args:
            classifier: Any BaseClassifier instance
            data_loader: EducationDataLoader instance
            layer1_builder: Layer1PromptBuilder instance (with V2/V3 methods)
            clip_names: List of clip names to process
            verbose: Print progress

        Returns:
            List of ClassificationResult objects
        """
        from models.base_classifier import ClassificationResult

        results = []

        for i, clip_name in enumerate(clip_names, 1):
            if verbose:
                print(f"[{i}/{len(clip_names)}] Processing: {clip_name}")

            start_time = time.time()

            try:
                # Load data
                data = data_loader.load_data(clip_name, modality=self.modality)
                transcript_text = data.get('transcript_text', '')

                # Build V2 or V3 prompt
                if self.prompt_version == 'v2':
                    prompt = layer1_builder.build_prompt_v2(transcript_text)
                else:  # v3
                    prompt = layer1_builder.build_prompt_v3(transcript_text)

                # Call model for response
                raw_response = classifier._generate_response(prompt, max_tokens=2048)

                # Parse 4-framework response
                parsed = layer1_builder.parse_v2_v3_response(raw_response)

                # Get primary classification (highest type across frameworks)
                primary_cat, primary_type = layer1_builder.get_v2_v3_primary_classification(parsed)

                inference_time = time.time() - start_time

                # Create result with V2/V3 format
                result = ClassificationResult(
                    clip_name=clip_name,
                    modality=self.modality,
                    model_name=classifier.model_name,
                    layer1_prediction=primary_cat,
                    layer1_reasoning=f"D1:{parsed['discourse_1']['type']} D2:{parsed['discourse_2']['type']} D3:{parsed['discourse_3']['type']} BI:{parsed['big_idea']['type']}",
                    layer1_raw_response=raw_response,
                    layer2_prediction=primary_type,
                    layer2_reasoning="Primary from 4-framework",
                    layer2_raw_response="",
                    total_inference_time=inference_time
                )

                results.append(result)

                if verbose:
                    d1 = parsed['discourse_1']['type']
                    d2 = parsed['discourse_2']['type']
                    d3 = parsed['discourse_3']['type']
                    bi = parsed['big_idea']['type']
                    print(f"  D1:{d1} D2:{d2} D3:{d3} BI:{bi} -> Primary: {primary_cat} Type {primary_type}")
                    print(f"  Time: {inference_time:.2f}s")

            except Exception as e:
                if verbose:
                    print(f"  Error: {e}")

                error_result = ClassificationResult(
                    clip_name=clip_name,
                    modality=self.modality,
                    model_name=classifier.model_name,
                    error=str(e),
                    error_layer='v2v3_classification'
                )
                results.append(error_result)

        return results

    def save_results(self, results: List, is_partial: bool = False, accuracy_metrics: Dict = None):
        """Save experiment results to JSON with ground truth info"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "_partial" if is_partial else "_complete"

        output_file = self.results_dir / f"experiment_{self.modality}{suffix}_{timestamp}.json"

        # Build results with ground truth info
        results_with_gt = []
        multilabel_gt = getattr(self, '_multilabel_gt', {})

        for r in results:
            result_dict = r.to_dict()
            clip_name = result_dict['clip_name']

            # Add ground truth info if available
            if clip_name in multilabel_gt:
                gt_info = multilabel_gt[clip_name]
                pred = result_dict['layer1'].get('prediction') if result_dict.get('layer1') else None

                # Determine match type
                if pred is None:
                    match_type = 'null'
                elif pred in gt_info['valid_labels']:
                    match_type = 'primary' if pred == gt_info['primary_label'] else 'alternative'
                else:
                    match_type = 'wrong'

                result_dict['ground_truth'] = {
                    'primary_label': gt_info['primary_label'],
                    'valid_labels': list(gt_info['valid_labels']),
                    'is_multilabel': gt_info['is_multilabel'],
                    'match_type': match_type
                }

            results_with_gt.append(result_dict)

        results_data = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'model': self.config['description'],
                'model_name': self.model_name,
                'modality': self.modality,
                'num_samples': len(results)
            },
            'config': {
                'prompt_version': self.prompt_version,
                'use_few_shot': self.use_few_shot,
                'use_cot': self.use_cot,
                'csv_path': self.csv_path,
                'generation_config': self.classifier.get_generation_config() if hasattr(self, 'classifier') and self.classifier else {}
            },
            'results': results_with_gt,
            'statistics': self.calculate_statistics(results)
        }

        # Add accuracy metrics if available
        if accuracy_metrics:
            results_data['accuracy'] = accuracy_metrics

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)

        print(f"Results saved to: {output_file}")
        return output_file

    def calculate_statistics(self, results: List) -> Dict[str, Any]:
        """Calculate experiment statistics"""
        successful = [r for r in results if r.error is None]

        if not successful:
            return {'success_rate': 0.0}

        # Layer 1 distribution
        layer1_counts = {}
        for r in successful:
            result_dict = r.to_dict()
            if 'layer1' in result_dict and result_dict['layer1']:
                pred = result_dict['layer1'].get('prediction')
                if pred:
                    layer1_counts[pred] = layer1_counts.get(pred, 0) + 1

        # Layer 2 distribution
        layer2_counts = {}
        for r in successful:
            result_dict = r.to_dict()
            if 'layer2' in result_dict and result_dict['layer2']:
                pred = result_dict['layer2'].get('prediction')
                if pred is not None:
                    layer2_counts[str(pred)] = layer2_counts.get(str(pred), 0) + 1

        # Timing statistics
        times = [r.total_inference_time for r in successful]

        return {
            'success_rate': len(successful) / len(results),
            'layer1_distribution': layer1_counts,
            'layer2_distribution': layer2_counts,
            'timing': {
                'mean': np.mean(times),
                'std': np.std(times),
                'min': np.min(times),
                'max': np.max(times)
            }
        }

    def build_multilabel_gt(self, gt_df) -> Dict[str, Dict]:
        """
        Build multilabel ground truth mapping.

        For video clips with the same time range, collect all valid labels.
        This allows predictions to match any of the valid labels.

        Returns:
            Dictionary: clip_name -> {
                'primary_label': str,
                'valid_labels': set of normalized labels,
                'is_multilabel': bool,
                'start_seconds': float,
                'end_seconds': float
            }
        """
        from collections import defaultdict

        label_mapping = {
            'big idea': 'Big Idea',
            'discourse 1': 'Discourse 1',
            'discourse 2': 'Discourse 2',
            'discourse 3': 'Discourse 3'
        }

        # Group by video file + time range to find multilabel samples
        time_groups = defaultdict(set)
        for _, row in gt_df.iterrows():
            key = (row['filename'], row['start_seconds'], row['end_seconds'])
            label = label_mapping.get(row['label_normalized'].strip().lower(), row['label_normalized'])
            time_groups[key].add(label)

        # Build multilabel ground truth for each clip_name
        multilabel_gt = {}
        for _, row in gt_df.iterrows():
            filename_stem = row['filename'].replace('.txt', '')
            row_num = row['row_number']
            clip_name = f"{filename_stem}-{row_num}"

            key = (row['filename'], row['start_seconds'], row['end_seconds'])
            valid_labels = time_groups[key]
            primary_label = label_mapping.get(row['label_normalized'].strip().lower(), row['label_normalized'])

            multilabel_gt[clip_name] = {
                'primary_label': primary_label,
                'valid_labels': valid_labels,
                'is_multilabel': len(valid_labels) > 1,
                'start_seconds': row['start_seconds'],
                'end_seconds': row['end_seconds']
            }

        return multilabel_gt

    def calculate_accuracy(self, results: List) -> Dict[str, Any]:
        """
        Calculate accuracy by comparing predictions with ground truth.

        Supports multilabel evaluation: if a video clip has multiple valid labels
        (same time range, different discourse types), prediction matching any
        of them is considered correct.

        Args:
            results: List of ClassificationResult objects

        Returns:
            Dictionary containing accuracy metrics with multilabel support
        """
        # Load ground truth from CSV
        try:
            gt_df = pd.read_csv(self.csv_path)
        except Exception as e:
            print(f"Warning: Could not load ground truth CSV: {e}")
            return {}

        # Build multilabel ground truth
        multilabel_gt = self.build_multilabel_gt(gt_df)

        # Store for later use (e.g., in save_results)
        self._multilabel_gt = multilabel_gt

        # Calculate accuracy with multilabel support
        correct_layer1 = 0
        matched_by_primary = 0
        matched_by_alternative = 0
        total_valid = 0
        total_multilabel = 0
        predictions = []
        gt_labels = []  # Primary labels for confusion matrix
        valid_labels_list = []  # All valid labels for multilabel F1/Precision/Recall
        categories = ['Big Idea', 'Discourse 1', 'Discourse 2', 'Discourse 3']

        for r in results:
            result_dict = r.to_dict()
            clip_name = result_dict['clip_name']
            pred = result_dict['layer1'].get('prediction') if result_dict.get('layer1') else None

            if clip_name in multilabel_gt and pred is not None:
                gt_info = multilabel_gt[clip_name]
                primary_label = gt_info['primary_label']
                valid_labels = gt_info['valid_labels']
                is_multilabel = gt_info['is_multilabel']

                total_valid += 1
                if is_multilabel:
                    total_multilabel += 1

                predictions.append(pred)
                gt_labels.append(primary_label)
                valid_labels_list.append(valid_labels)

                # Check if prediction matches any valid label
                if pred in valid_labels:
                    correct_layer1 += 1
                    if pred == primary_label:
                        matched_by_primary += 1
                    else:
                        matched_by_alternative += 1

        if total_valid == 0:
            return {'error': 'No valid predictions to evaluate'}

        # Overall accuracy
        accuracy = correct_layer1 / total_valid

        # Per-class accuracy (based on primary label)
        per_class = {}
        confusion = {gt: {pred: 0 for pred in categories} for gt in categories}

        for gt, pred in zip(gt_labels, predictions):
            if gt in confusion and pred in categories:
                confusion[gt][pred] += 1

        for cat in categories:
            total_gt = sum(1 for g in gt_labels if g == cat)
            correct = confusion.get(cat, {}).get(cat, 0)
            if total_gt > 0:
                per_class[cat] = {
                    'total': total_gt,
                    'correct': correct,
                    'accuracy': correct / total_gt
                }

        # Ground truth distribution
        gt_distribution = {}
        for g in gt_labels:
            gt_distribution[g] = gt_distribution.get(g, 0) + 1

        # Calculate F1, Precision, Recall using sklearn with multilabel support
        macro_f1, macro_precision, macro_recall = 0.0, 0.0, 0.0
        weighted_f1, weighted_precision, weighted_recall = 0.0, 0.0, 0.0

        if predictions and gt_labels:
            # For multilabel support: if prediction matches any valid label, count as correct
            gt_labels_adjusted = []
            for pred, valid_labels, primary in zip(predictions, valid_labels_list, gt_labels):
                if pred in valid_labels:
                    gt_labels_adjusted.append(pred)
                else:
                    gt_labels_adjusted.append(primary)

            # Macro averages (treat all classes equally)
            precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
                gt_labels_adjusted, predictions, labels=categories, average='macro', zero_division=0
            )
            macro_f1 = float(f1_macro)
            macro_precision = float(precision_macro)
            macro_recall = float(recall_macro)

            # Weighted averages (weight by class support)
            precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
                gt_labels_adjusted, predictions, labels=categories, average='weighted', zero_division=0
            )
            weighted_f1 = float(f1_weighted)
            weighted_precision = float(precision_weighted)
            weighted_recall = float(recall_weighted)

        return {
            'layer1_accuracy': accuracy,
            'macro_f1': macro_f1,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'weighted_f1': weighted_f1,
            'weighted_precision': weighted_precision,
            'weighted_recall': weighted_recall,
            'total_samples': len(results),
            'valid_predictions': total_valid,
            'null_predictions': len(results) - total_valid,
            'correct_predictions': correct_layer1,
            'multilabel_stats': {
                'total_multilabel_samples': total_multilabel,
                'matched_by_primary': matched_by_primary,
                'matched_by_alternative': matched_by_alternative,
                'unmatched': total_valid - correct_layer1
            },
            'per_class_accuracy': per_class,
            'confusion_matrix': confusion,
            'ground_truth_distribution': gt_distribution
        }

def main():
    parser = argparse.ArgumentParser(description='Run batch experiments')
    parser.add_argument('--model', type=str, required=True,
                       choices=list(MODEL_CONFIGS.keys()),
                       help='Model to test')
    parser.add_argument('--modality', type=str, default='text',
                       choices=['text', 'vision_text', 'vision_audio'],
                       help='Modality to test')
    parser.add_argument('--num-samples', type=int, default=113,
                       help='Number of samples to test (default: all 113)')
    parser.add_argument('--few-shot', action='store_true',
                       help='Use few-shot prompts instead of zero-shot')
    parser.add_argument('--cot', action='store_true',
                       help='Use Chain-of-Thought prompts with step-by-step reasoning examples')
    parser.add_argument('--csv-path', type=str, default='data/discourse_data.csv',
                       help='Path to CSV file with sample data (default: data/discourse_data.csv)')
    parser.add_argument('--api-key', type=str, default=None,
                       help='API key for Claude model (required for --model claude)')
    parser.add_argument('--base-url', type=str, default=None,
                       help='Custom API endpoint for Claude (e.g., http://localhost:5201)')
    parser.add_argument('--prompt-version', type=str, default='v1',
                       choices=['v1', 'v2', 'v3'],
                       help='Prompt version: v1 (original 2-layer), v2 (concise 4-framework), v3 (detailed 4-framework)')

    args = parser.parse_args()

    # Create runner
    runner = ExperimentRunner(
        model_name=args.model,
        modality=args.modality,
        use_few_shot=args.few_shot,
        use_cot=args.cot,
        csv_path=args.csv_path,
        api_key=args.api_key,
        base_url=args.base_url,
        prompt_version=args.prompt_version
    )

    # Run experiment
    runner.run_experiment(num_samples=args.num_samples)


if __name__ == "__main__":
    main()