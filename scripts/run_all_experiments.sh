#!/bin/bash
#
# Complete Experiment Execution Script
#
# Runs all models with all modalities (zero-shot, few-shot, and cot)
#
# Usage:
#   bash scripts/run_all_experiments.sh
#
# Configuration:
#   - CUDA_VISIBLE_DEVICES: GPUs to use (default: 0,1,2,3,4,5)
#   - NUM_SAMPLES: Number of samples per experiment
#   - SKIP_LOCAL: Set to 1 to skip local models
#   - SKIP_API: Set to 1 to skip API models
#   - ONLY_MODEL: Run only specified model (e.g., ONLY_MODEL=mistral)
#
# Environment Variables (from ~/.zshrc):
#   - CLAUDE_PROXY_API_KEY: Claude API key
#   - OPENAI_API_KEY: OpenAI API key
#   - GEMINI_API_KEY: Gemini API key

# Note: Don't use 'set -e' as it conflicts with arithmetic operations like ((var++))

# ============================================================
# Activate Virtual Environment (uncomment and adjust path as needed)
# ============================================================
# source ./venv/bin/activate

# ============================================================
# Configuration
# ============================================================

# HuggingFace model cache directory (set via environment or use default)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME}"

# GPU configuration (specify which GPUs to use)
# Default: GPU 0-5 - can be overridden via environment variable
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"

# API Keys from environment variables
CLAUDE_API_KEY="${CLAUDE_PROXY_API_KEY:-}"
CHATGPT_API_KEY="${OPENAI_API_KEY:-}"
GEMINI_API_KEY="${GEMINI_API_KEY:-}"
QWEN3_API_KEY="${DEEPINFRA_API_KEY:-}"

# Claude proxy base URL (set via environment or use default)
CLAUDE_BASE_URL="${CLAUDE_BASE_URL:-http://localhost:5202}"

# Number of samples (default 113, set smaller for quick testing)
NUM_SAMPLES="${NUM_SAMPLES:-113}"

# Dataset path
CSV_PATH="data/discourse_data.csv"

# Prompt version
PROMPT_VERSION="v1"

# Skip options
SKIP_LOCAL="${SKIP_LOCAL:-0}"
SKIP_API="${SKIP_API:-0}"
ONLY_MODEL="${ONLY_MODEL:-}"

# Log directory
LOG_DIR="logs/experiments_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

# ============================================================
# Model Definitions
# ============================================================

# Local models and their supported modalities
declare -A LOCAL_MODELS
LOCAL_MODELS["mistral"]="text"
LOCAL_MODELS["llama33"]="text"
LOCAL_MODELS["gptoss"]="text"
LOCAL_MODELS["internvl"]="text vision_text"

# API models and their supported modalities
declare -A API_MODELS
API_MODELS["claude"]="text"
API_MODELS["chatgpt"]="text vision_text"
API_MODELS["gemini"]="text vision_text"
API_MODELS["qwen3_vl_api"]="text vision_text"

# ============================================================
# Helper Functions
# ============================================================

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

get_api_args() {
    local model=$1
    local api_args=""

    case "$model" in
        claude|claude_opus)
            if [ -n "$CLAUDE_API_KEY" ]; then
                api_args="--api-key $CLAUDE_API_KEY --base-url $CLAUDE_BASE_URL"
            fi
            ;;
        chatgpt)
            if [ -n "$CHATGPT_API_KEY" ]; then
                api_args="--api-key $CHATGPT_API_KEY"
            fi
            ;;
        gemini)
            if [ -n "$GEMINI_API_KEY" ]; then
                api_args="--api-key $GEMINI_API_KEY"
            fi
            ;;
        qwen3_vl_api)
            if [ -n "$QWEN3_API_KEY" ]; then
                api_args="--api-key $QWEN3_API_KEY"
            fi
            ;;
    esac

    echo "$api_args"
}

run_experiment() {
    local model=$1
    local modality=$2
    local mode=$3  # 0=zero-shot, 1=few-shot, 2=cot
    local api_args=$4

    local mode_name=""
    local mode_flag=""
    case "$mode" in
        0) mode_name="zero-shot" ;;
        1) mode_name="few-shot"; mode_flag="--few-shot" ;;
        2) mode_name="cot"; mode_flag="--cot" ;;
    esac

    local log_file="$LOG_DIR/${model}_${modality}_${mode_name}.log"

    log "------------------------------------------------------------"
    log "Model: $model | Modality: $modality | Mode: $mode_name"
    log "Log: $log_file"
    log "------------------------------------------------------------"

    # Build command
    local cmd="python experiments/run_batch_experiments.py \
        --model $model \
        --modality $modality \
        --num-samples $NUM_SAMPLES \
        --csv-path $CSV_PATH \
        --prompt-version $PROMPT_VERSION \
        $mode_flag \
        $api_args"

    log "Executing: $cmd"

    # Execute and log
    if eval "$cmd" 2>&1 | tee "$log_file"; then
        log "[SUCCESS] $model $modality $mode_name completed"
        return 0
    else
        log "[FAILED] $model $modality $mode_name failed"
        return 1
    fi
}

# ============================================================
# Main Execution
# ============================================================

echo "============================================================"
echo "Complete Experiment Execution Script"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "  HF_HOME: $HF_HOME"
echo "  Num Samples: $NUM_SAMPLES"
echo "  CSV Path: $CSV_PATH"
echo "  Prompt Version: $PROMPT_VERSION"
echo "  Log Directory: $LOG_DIR"
echo "  Skip Local Models: $SKIP_LOCAL"
echo "  Skip API Models: $SKIP_API"
echo ""
echo "API Keys Status:"
echo "  CLAUDE_API_KEY: $([ -n "$CLAUDE_API_KEY" ] && echo "SET" || echo "NOT SET")"
echo "  CHATGPT_API_KEY: $([ -n "$CHATGPT_API_KEY" ] && echo "SET" || echo "NOT SET")"
echo "  GEMINI_API_KEY: $([ -n "$GEMINI_API_KEY" ] && echo "SET" || echo "NOT SET")"
echo "  QWEN3_API_KEY: $([ -n "$QWEN3_API_KEY" ] && echo "SET" || echo "NOT SET")"
if [ -n "$ONLY_MODEL" ]; then
    echo "  Only Model: $ONLY_MODEL"
fi
echo ""

# Statistics
total_experiments=0
successful_experiments=0
failed_experiments=0

# ============================================================
# Execute Local Model Experiments
# ============================================================

if [ "$SKIP_LOCAL" -ne 1 ]; then
    log "============================================================"
    log "Starting Local Model Experiments"
    log "============================================================"

    for model in "${!LOCAL_MODELS[@]}"; do
        # If ONLY_MODEL is set, only run that model
        if [ -n "$ONLY_MODEL" ] && [ "$model" != "$ONLY_MODEL" ]; then
            continue
        fi

        modalities="${LOCAL_MODELS[$model]}"

        log ""
        log "=========================================="
        log "Model: $model"
        log "Supported Modalities: $modalities"
        log "=========================================="

        for modality in $modalities; do
            # Zero-shot
            total_experiments=$((total_experiments + 1))
            if run_experiment "$model" "$modality" 0 ""; then
                successful_experiments=$((successful_experiments + 1))
            else
                failed_experiments=$((failed_experiments + 1))
            fi

            # Few-shot
            total_experiments=$((total_experiments + 1))
            if run_experiment "$model" "$modality" 1 ""; then
                successful_experiments=$((successful_experiments + 1))
            else
                failed_experiments=$((failed_experiments + 1))
            fi

            # CoT (Chain-of-Thought)
            total_experiments=$((total_experiments + 1))
            if run_experiment "$model" "$modality" 2 ""; then
                successful_experiments=$((successful_experiments + 1))
            else
                failed_experiments=$((failed_experiments + 1))
            fi
        done
    done
fi

# ============================================================
# Execute API Model Experiments
# ============================================================

if [ "$SKIP_API" -ne 1 ]; then
    log "============================================================"
    log "Starting API Model Experiments"
    log "============================================================"

    for model in "${!API_MODELS[@]}"; do
        # If ONLY_MODEL is set, only run that model
        if [ -n "$ONLY_MODEL" ] && [ "$model" != "$ONLY_MODEL" ]; then
            continue
        fi

        # Get API arguments for this model
        api_args=$(get_api_args "$model")

        if [ -z "$api_args" ]; then
            log "[WARN] No API key for $model, skipping"
            continue
        fi

        modalities="${API_MODELS[$model]}"

        log ""
        log "=========================================="
        log "API Model: $model"
        log "Supported Modalities: $modalities"
        log "=========================================="

        for modality in $modalities; do
            # Zero-shot
            total_experiments=$((total_experiments + 1))
            if run_experiment "$model" "$modality" 0 "$api_args"; then
                successful_experiments=$((successful_experiments + 1))
            else
                failed_experiments=$((failed_experiments + 1))
            fi

            # Few-shot
            total_experiments=$((total_experiments + 1))
            if run_experiment "$model" "$modality" 1 "$api_args"; then
                successful_experiments=$((successful_experiments + 1))
            else
                failed_experiments=$((failed_experiments + 1))
            fi

            # CoT (Chain-of-Thought)
            total_experiments=$((total_experiments + 1))
            if run_experiment "$model" "$modality" 2 "$api_args"; then
                successful_experiments=$((successful_experiments + 1))
            else
                failed_experiments=$((failed_experiments + 1))
            fi
        done
    done
fi

# ============================================================
# Summary
# ============================================================

echo ""
echo "============================================================"
echo "Experiment Execution Complete"
echo "============================================================"
echo ""
echo "Total: $total_experiments experiments"
echo "Successful: $successful_experiments"
echo "Failed: $failed_experiments"
echo ""
echo "Log Directory: $LOG_DIR"
echo ""

# List all log files
echo "Log Files:"
ls -la "$LOG_DIR"

if [ $failed_experiments -gt 0 ]; then
    echo ""
    echo "[WARN] $failed_experiments experiments failed, check logs for details"
    exit 1
fi

exit 0
