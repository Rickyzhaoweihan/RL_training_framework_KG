#!/bin/bash
#
# Simple DDP Training for 3x H100 GPUs
# No FSDP - just model replication with LoRA
#

set -x

# Setup scratch directory and caches
SCRATCH="/scratch/drjieliu_root/drjieliu/rickyhan"
mkdir -p "$SCRATCH"/hf_caches/{datasets,hub,transformers,tmp} "$SCRATCH"/torch_cache

export HF_DATASETS_CACHE="$SCRATCH/hf_caches/datasets"
export HF_HOME="$SCRATCH/hf_caches/hub"
export HF_HUB_CACHE="$SCRATCH/hf_caches/hub"
export TRANSFORMERS_CACHE="$SCRATCH/hf_caches/transformers"
export TMPDIR="$SCRATCH/hf_caches/tmp"
export TORCH_HOME="$SCRATCH/torch_cache"

# Increase file descriptor limit
ulimit -n 1048576

# Set CUDA memory configuration
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Disable P2P for stability
export NCCL_P2P_DISABLE=1

# Use 3 H100 GPUs (80GB each)
export CUDA_VISIBLE_DEVICES=0,1,2

# Model and data paths
MODEL_PATH="/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/models/qwen2.5-coder-14b"
TRAIN_DATA="sft_data/text2cypher_train.parquet"
OUTPUT_DIR="outputs/sft_simple_h100"

# Training configuration - FIXED: Better hyperparameters for learning
EPOCHS=5              # More epochs to see convergence
BATCH_SIZE=1          # Per GPU (memory constrained)
MAX_LENGTH=2048       # Good length for Text2Cypher
LR=5e-5               # 10x higher! (was 5e-6) - CRITICAL FIX
LORA_RANK=32          # Higher rank (was 16) - better capacity
LORA_ALPHA=16         # Match rank/2 (was 8)

echo "=========================================="
echo "Simple DDP SFT Training (3x H100)"
echo "=========================================="
echo "Model: $MODEL_PATH"
echo "Train data: $TRAIN_DATA"
echo "Output: $OUTPUT_DIR"
echo "GPUs: 3x H100 (80GB each)"
echo "Strategy: DDP with full model replication"
echo "Trainable: LoRA adapters only (~100MB)"
echo "Epochs: $EPOCHS"
echo "Batch size per GPU: $BATCH_SIZE"
echo "Total batch size: $((BATCH_SIZE * 3))"
echo "Max length: $MAX_LENGTH"
echo "Learning rate: $LR"
echo "LoRA rank: $LORA_RANK"
echo "=========================================="

# Run training with torchrun
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=3 \
    train_sft_simple.py \
    --model_path "$MODEL_PATH" \
    --train_data "$TRAIN_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --max_length $MAX_LENGTH \
    --lr $LR \
    --lora_rank $LORA_RANK \
    --lora_alpha $LORA_ALPHA

echo ""
echo "=========================================="
echo "Training complete!"
echo "Checkpoints saved to: $OUTPUT_DIR"
echo "=========================================="

