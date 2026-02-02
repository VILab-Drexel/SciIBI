"""
Unified Test Script - Test all 5 models

Quick verification that all model classifiers are implemented correctly
"""

import os
import sys
# Project root should be in PYTHONPATH

import argparse
from pathlib import Path
import json
import time
from datetime import datetime

# Import all model classifiers
from models.gptoss_classifier import GPTOSSClassifier
from models.mistral_classifier import MistralClassifier
from models.qwen_vl_classifier import QwenVLClassifier
from models.internvl_classifier import InternVLClassifier
from models.qwen_omni_classifier import QwenOmniClassifier
from models.mock_classifier import MockClassifier

# Import data and prompt modules
from data.data_loader import EducationDataLoader
from prompts.layer1_prompts import Layer1PromptBuilder
from prompts.layer2_prompts import Layer2PromptBuilder
from models.base_classifier import batch_classify


# Model configurations
MODEL_CONFIGS = {
    'gptoss': {
        'class': GPTOSSClassifier,
        'modalities': ['text'],
        'device': 'cuda:0',
        'memory': '16GB',
        'description': 'GPT-OSS-20B (text-only)',
        'kwargs': {}
    },
    'mistral': {
        'class': MistralClassifier,
        'modalities': ['text'],
        'device': 'cuda:0',
        'memory': '14GB',
        'description': 'Mistral-7B-Instruct',
        'kwargs': {'use_quantization': False}
    },
    'qwen_vl': {
        'class': QwenVLClassifier,
        'modalities': ['text', 'vision_text'],
        'device': 'cuda:0',
        'memory': '30GB',
        'description': 'Qwen2-VL-7B (text + vision)',
        'kwargs': {'use_flash_attention': False}
    },
    'internvl': {
        'class': InternVLClassifier,
        'modalities': ['text', 'vision_text'],
        'device': 'auto',
        'memory': '160GB (or 40GB with 4-bit)',
        'description': 'InternVL3-78B (text + vision, temporal modeling)',
        'kwargs': {'load_in_4bit': True, 'load_in_8bit': False}
    },
    'qwen_omni': {
        'class': QwenOmniClassifier,
        'modalities': ['text', 'vision_text', 'vision_audio'],
        'device': 'cuda:0',
        'memory': '30GB',
        'description': 'Qwen3-Omni (all modalities)',
        'kwargs': {'use_flash_attention': True}
    },
    'mock': {
        'class': MockClassifier,
        'modalities': ['text', 'vision_text', 'vision_audio'],
        'device': 'cpu',
        'memory': '0GB',
        'description': 'Mock model for testing',
        'kwargs': {}
    }
}


def test_single_model(
    model_name: str,
    modality: str,
    num_samples: int = 1,
    load_model: bool = False
):
    """
    Test a single model

    Args:
        model_name: Model name
        modality: Test modality
        num_samples: Number of test samples
        load_model: Whether to actually load the model (False = only test structure)
    """
    print("=" * 80)
    print(f"TESTING: {model_name.upper()}")
    print("=" * 80)

    if model_name not in MODEL_CONFIGS:
        print(f"❌ Unknown model: {model_name}")
        print(f"   Available models: {list(MODEL_CONFIGS.keys())}")
        return

    config = MODEL_CONFIGS[model_name]

    # Check modality support
    if modality not in config['modalities']:
        print(f"❌ Model {model_name} does not support {modality}")
        print(f"   Supported modalities: {config['modalities']}")
        return

    print(f"\nModel: {config['description']}")
    print(f"Memory requirement: {config['memory']}")
    print(f"Testing modality: {modality}")
    print(f"Number of samples: {num_samples}")
    print(f"Load actual model: {load_model}")

    # Initialize classifier
    print("\n[1/5] Initializing classifier...")
    classifier = config['class'](device=config['device'], **config['kwargs'])
    print(f"Classifier initialized: {classifier}")

    # Test modality support
    print("\n[2/5] Testing modality support...")
    for mod in ['text', 'vision_text', 'vision_audio']:
        supported = classifier.supports_modality(mod)
        status = "Good" if supported else "Bad"
        print(f"   {status} {mod}")

    if not load_model:
        print("\n[3/5] Skipping model loading (load_model=False)")
        print("\nBasic structure test passed!")
        return

    # Load model
    print("\n[3/5] Loading model...")
    try:
        classifier.load_model()
        print("Model loaded successfully")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # Load data (paths configurable via environment variables)
    print("\n[4/5] Loading test data...")
    data_root = os.environ.get('SCIIBI_DATA_ROOT', './data')
    data_loader = EducationDataLoader(
        csv_path=os.environ.get('SCIIBI_CSV_PATH', f'{data_root}/dataset.csv'),
        video_dir=os.environ.get('SCIIBI_VIDEO_DIR', f'{data_root}/clips'),
        transcript_dir=os.environ.get('SCIIBI_TRANSCRIPT_DIR', f'{data_root}/transcripts')
    )

    layer1_builder = Layer1PromptBuilder()
    layer2_builder = Layer2PromptBuilder()

    clips = data_loader.get_clip_names()[:num_samples]
    print(f"Loaded {len(clips)} test samples")

    # Run classification
    print("\n[5/5] Running classification...")
    start_time = time.time()

    results = batch_classify(
        classifier=classifier,
        data_loader=data_loader,
        clip_names=clips,
        layer1_prompt_builder=layer1_builder,
        layer2_prompt_builder=layer2_builder,
        modality=modality,
        verbose=True
    )

    total_time = time.time() - start_time

    # Display results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    successful = [r for r in results if r.error is None]
    print(f"Success rate: {len(successful)}/{len(results)} ({len(successful)/len(results)*100:.1f}%)")
    print(f"Total time: {total_time:.2f}s")
    print(f"Avg time per sample: {total_time/len(results):.2f}s")

    # Save results
    results_base = os.environ.get('SCIIBI_RESULTS_DIR', './results')
    output_dir = Path(f"{results_base}/{model_name}")
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"test_{modality}_{timestamp}.json"

    results_data = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'model': config['description'],
            'modality': modality,
            'num_samples': len(clips),
            'total_time': total_time
        },
        'results': [r.to_dict() for r in results]
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_file}")


def test_all_models(load_model: bool = False):
    """Test basic structure of all models"""
    print("=" * 80)
    print("TESTING ALL MODELS")
    print("=" * 80)

    summary = []

    for model_name, config in MODEL_CONFIGS.items():
        if model_name == 'mock':
            continue  # Skip mock model

        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")

        try:
            # Initialize classifier
            classifier = config['class'](device=config['device'], **config['kwargs'])

            # Test modality support
            modality_support = {}
            for mod in ['text', 'vision_text', 'vision_audio']:
                modality_support[mod] = classifier.supports_modality(mod)

            status = "PASS"
            summary.append({
                'model': model_name,
                'status': status,
                'description': config['description'],
                'memory': config['memory'],
                'modalities': config['modalities']
            })

            print(f"{config['description']}")
            print(f"  Memory: {config['memory']}")
            print(f"  Modalities: {', '.join(config['modalities'])}")

        except Exception as e:
            status = "✗ FAIL"
            summary.append({
                'model': model_name,
                'status': status,
                'error': str(e)
            })
            print(f"✗ Failed: {e}")

    # Display summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for item in summary:
        print(f"{item['status']} {item['model']}: {item.get('description', item.get('error', 'Unknown'))}")

    print("\n" + "=" * 80)
    print(f"Total models tested: {len(summary)}")
    passed = len([s for s in summary if s['status'] == "PASS"])
    print(f"Passed: {passed}/{len(summary)}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='Test model classifiers')
    parser.add_argument('--model', type=str, default='all',
                       choices=list(MODEL_CONFIGS.keys()) + ['all'],
                       help='Model to test (default: all)')
    parser.add_argument('--modality', type=str, default='text',
                       choices=['text', 'vision_text', 'vision_audio'],
                       help='Modality to test (default: text)')
    parser.add_argument('--num-samples', type=int, default=1,
                       help='Number of samples to test (default: 1)')
    parser.add_argument('--load-model', action='store_true',
                       help='Actually load the model (requires GPU and downloads)')

    args = parser.parse_args()

    if args.model == 'all':
        test_all_models(load_model=args.load_model)
    else:
        test_single_model(
            model_name=args.model,
            modality=args.modality,
            num_samples=args.num_samples,
            load_model=args.load_model
        )


if __name__ == "__main__":
    main()