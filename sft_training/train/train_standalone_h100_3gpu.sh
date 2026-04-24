#!/bin/bash
#
# Standalone SFT Training for 3x H100 GPUs
# Pure PyTorch + Transformers + FSDP
# With 3 GPUs, each GPU only holds 1/3 of the model = much less memory!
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
VAL_DATA="sft_data/text2cypher_val.parquet"
OUTPUT_DIR="outputs/sft_standalone_h100_3gpu"

# Training configuration - FIXED: Attention gradients scale as seq_len^2
EPOCHS=3
BATCH_SIZE=1          # Per GPU
MAX_LENGTH=512        # CRITICAL: 2058^2 attention = 27GB, 512^2 = 1.6GB!
LR=5e-6
LORA_RANK=8           # Minimal to save memory
LORA_ALPHA=4

echo "=========================================="
echo "Standalone Text2Cypher SFT Training (3x H100)"
echo "=========================================="
echo "Model: $MODEL_PATH"
echo "Train data: $TRAIN_DATA"
echo "Output: $OUTPUT_DIR"
echo "GPUs: 3x H100 (80GB each)"
echo "Epochs: $EPOCHS"
echo "Batch size per GPU: $BATCH_SIZE"
echo "Total batch size: $((BATCH_SIZE * 3))"
echo "Max length: $MAX_LENGTH"
echo "Learning rate: $LR"
echo "LoRA rank: $LORA_RANK"
echo "Memory per GPU: ~24GB (model sharded 3 ways)"
echo "=========================================="

# Run training with torchrun
# Using SGD optimizer to avoid the 27GB optimizer state allocation
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=3 \
    train_sft_standalone.py \
    --model_path "$MODEL_PATH" \
    --train_data "$TRAIN_DATA" \
    --val_data "$VAL_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --max_length $MAX_LENGTH \
    --lr $LR \
    --lora_rank $LORA_RANK \
    --lora_alpha $LORA_ALPHA \
    --use_sgd

echo ""
echo "=========================================="
echo "Training complete!"
echo "Checkpoints saved to: $OUTPUT_DIR"
echo "=========================================="

