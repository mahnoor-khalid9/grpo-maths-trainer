#!/bin/bash
# GRPO Training Script - Optimized for RTX 4000 Ada (20GB VRAM)
# This script launches GRPO training for mathematical reasoning

set -e  # Exit on error

echo "========================================="
echo "GRPO Mathematical Reasoning Training"
echo "Optimized for RTX 4000 Ada (20GB VRAM)"
echo "========================================="

# Configuration
MODEL_NAME="Qwen/Qwen2.5-Math-7B-Base"
OUTPUT_DIR="./outputs/grpo_qwen_math"
DATA_DIR="./data/processed"
CONFIG_DIR="./config"

# Training hyperparameters (RTX 4000 Ada optimized)
NUM_EPOCHS=3
BATCH_SIZE=1
GRAD_ACCUM_STEPS=64  # Effective batch = 64 for single GPU
LEARNING_RATE=1e-6
MAX_LENGTH=2048

# GRPO specific (RTX 4000 Ada optimized)
NUM_SAMPLES_PER_PROMPT=32  # NOT 64! 32 for 20GB VRAM
KL_COEF=0.04

# Hardware settings
export CUDA_VISIBLE_DEVICES=0  # Use GPU 0 (RTX 4000 Ada)

# Logging
WANDB_PROJECT="grpo-math-reasoning"
WANDB_RUN_NAME="qwen-math-7b-grpo-$(date +%Y%m%d-%H%M%S)"
LOG_STEPS=10
SAVE_STEPS=500
EVAL_STEPS=500

# Create output directory
mkdir -p $OUTPUT_DIR
mkdir -p logs

# Log configuration
echo "Configuration:"
echo "  Model: $MODEL_NAME"
echo "  GPU: RTX 4000 Ada (20GB VRAM)"
echo "  Output: $OUTPUT_DIR"
echo "  Data: $DATA_DIR"
echo "  Batch size: $BATCH_SIZE x $GRAD_ACCUM_STEPS = $(($BATCH_SIZE * $GRAD_ACCUM_STEPS))"
echo "  Learning rate: $LEARNING_RATE"
echo "  Samples per prompt: $NUM_SAMPLES_PER_PROMPT"
echo "  LoRA: Enabled (required for 20GB)"
echo "  Flash Attention: Enabled (2-3x speedup)"
echo "========================================="

# Check if data exists
if [ ! -f "$DATA_DIR/train.jsonl" ]; then
    echo "❌ Error: Training data not found at $DATA_DIR/train.jsonl"
    echo "Please run: python data/prepare_data.py"
    exit 1
fi

# Check if config exists
if [ ! -f "$CONFIG_DIR/model_config.yaml" ]; then
    echo "❌ Error: Configuration not found at $CONFIG_DIR/model_config.yaml"
    exit 1
fi

echo "✅ All checks passed. Starting training..."
echo ""

# Single GPU training (RTX 4000 Ada)
echo "Running on RTX 4000 Ada (single GPU)..."
python src/grpo_trainer.py \
    --config $CONFIG_DIR/model_config.yaml \
    --output_dir $OUTPUT_DIR \
    --train_file $DATA_DIR/train.jsonl \
    --val_file $DATA_DIR/val.jsonl \
    --num_epochs $NUM_EPOCHS \
    --batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --learning_rate $LEARNING_RATE \
    --max_length $MAX_LENGTH \
    --num_samples_per_prompt $NUM_SAMPLES_PER_PROMPT \
    --kl_coef $KL_COEF \
    --logging_steps $LOG_STEPS \
    --save_steps $SAVE_STEPS \
    --eval_steps $EVAL_STEPS \
    --wandb_project $WANDB_PROJECT \
    --wandb_run_name $WANDB_RUN_NAME \
    2>&1 | tee logs/train_$(date +%Y%m%d-%H%M%S).log

echo ""
echo "========================================="
echo "✅ Training completed!"
echo "Model saved to: $OUTPUT_DIR"
echo "========================================="

# Show final model location
echo ""
echo "To use the trained model:"
echo "  from transformers import AutoModelForCausalLM, AutoTokenizer"
echo "  model = AutoModelForCausalLM.from_pretrained('$OUTPUT_DIR/final')"
echo "  tokenizer = AutoTokenizer.from_pretrained('$OUTPUT_DIR/final')"
