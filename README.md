# SciIBI: Science Inquiry-Based Instruction Benchmark

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/SciIBI.git
cd SciIBI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Data Preparation

### Dataset Format

SciIBI expects a CSV file with the following columns:

```csv
filename,label,description,groundtruth_discourse,groundtruth_practice
clip_001.mp4,Discourse 1,Teacher elicits student ideas,D1-3,Practice 2-1
```

### Directory Structure

```
your_data_directory/
├── clips/                    # Video clips (.mp4)
│   ├── clip_001.mp4
│   └── ...
├── transcripts/              # Transcript files (.json)
│   ├── clip_001.json
│   └── ...
└── dataset.csv               # Main dataset file
```

### Transcript Format

JSON files with speaker-labeled utterances:

```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 5.2,
      "text": "What do you think will happen?",
      "speaker": "Teacher"
    }
  ]
}
```

## Quick Start

### Run Experiment with Local Model

```bash
# Test with 2 samples
python experiments/run_batch_experiments.py \
    --model mistral \
    --modality text \
    --num-samples 2 \
    --csv-path path/to/your/dataset.csv

# Full experiment (113 samples)
python experiments/run_batch_experiments.py \
    --model internvl \
    --modality vision_text \
    --csv-path path/to/your/dataset.csv
```

### Run Experiment with API Model

```bash
# Set API key as environment variable
export OPENAI_API_KEY="your-key-here"

python experiments/run_batch_experiments.py \
    --model chatgpt \
    --modality vision_text \
    --api-key "$OPENAI_API_KEY" \
    --csv-path path/to/your/dataset.csv
```

### Run All Experiments

```bash
# Configure environment variables first
export OPENAI_API_KEY="..."
export CLAUDE_PROXY_API_KEY="..."
export GEMINI_API_KEY="..."
export DEEPINFRA_API_KEY="..."

# Run batch experiments
bash scripts/run_all_experiments.sh
```

## Prompting Strategies

The benchmark supports three prompting modes:

| Mode | Flag | Description |
|------|------|-------------|
| Zero-shot | (default) | No examples, task instructions only |
| Few-shot | `--few-shot` | 4 exemplars (one per category) |
| Chain-of-Thought | `--cot` | Step-by-step reasoning |

```bash
# Zero-shot (default)
python experiments/run_batch_experiments.py --model claude --modality text

# Few-shot
python experiments/run_batch_experiments.py --model claude --modality text --few-shot

# Chain-of-Thought
python experiments/run_batch_experiments.py --model claude --modality text --cot
```

## Supported Models

### Local Models

| Model | Class | Modalities |
|-------|-------|------------|
| Mistral-7B | `MistralClassifier` | text |
| Llama-3.3-70B | `Llama33Classifier` | text |
| GPT-OSS-20B | `GPTOSSClassifier` | text |
| InternVL3-78B | `InternVLClassifier` | text, vision_text |

### API Models

| Model | Class | Modalities |
|-------|-------|------------|
| Claude Sonnet 4.5 | `ClaudeClassifier` | text |
| GPT-4o | `ChatGPTClassifier` | text, vision_text |
| Gemini-2.5-Pro | `GeminiClassifier` | text, vision_text |
| Qwen3-VL-235B | `Qwen3VLAPIClassifier` | text, vision_text |

## Adding New Models

1. Create `models/your_model_classifier.py`
2. Inherit from `BaseClassifier`
3. Implement required methods:

```python
from models.base_classifier import BaseClassifier

class YourModelClassifier(BaseClassifier):
    def load_model(self):
        # Load your model
        pass

    def supports_modality(self, modality: str) -> bool:
        return modality in ['text', 'vision_text']

    def predict_layer1(self, sample, modality):
        # Return: {'answer': 'D1', 'reasoning': '...', 'raw_response': '...'}
        pass

    def predict_layer2(self, sample, modality, layer1_prediction):
        # Return: {'answer': '3', 'reasoning': '...', 'raw_response': '...'}
        pass
```

4. Register in `experiments/run_batch_experiments.py`

## Project Structure

```
SciIBI/
├── data/                    # Data loading utilities
│   ├── data_loader.py       # Main data loader
│   ├── few_shot_loader.py   # Few-shot examples
│   ├── audio_extractor.py   # Audio processing
│   └── transcript_loader.py # Transcript loading
│
├── prompts/                 # Prompt generation
│   ├── layer1_prompts.py    # CIP classification prompts
│   └── layer2_prompts.py    # Sophistication level prompts
│
├── models/                  # Model implementations
│   ├── base_classifier.py   # Abstract base class
│   └── *_classifier.py      # Model-specific implementations
│
├── experiments/             # Experiment runners
│   ├── run_batch_experiments.py
│   ├── test_all_models.py
│   └── evaluate_predictions.py
│
├── tools/                   # Data preparation utilities
│   ├── anno_process.py      # Annotation processing
│   └── ...
│
└── scripts/
    └── run_all_experiments.sh
```
