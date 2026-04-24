#!/bin/bash
#
# SFT Training Script for Text2Cypher Agent
# Optimized for 4x L40S GPUs (48GB each) - Memory-Safe Configuration
#

set -x

# Setup scratch directory and caches (following deepcoder pattern)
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

# Use all 4 L40S GPUs
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Model path (local)
MODEL_PATH="/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/models/qwen2.5-coder-14b"

# Data paths
TRAIN_DATA="sft_data/text2cypher_train.parquet"
VAL_DATA="sft_data/text2cypher_val.parquet"

# Output directory
OUTPUT_DIR="outputs/text2cypher_sft_l40s"

# Training configuration optimized for 4x L40S (48GB each)
# Conservative settings to avoid OOM
EPOCHS=3
BATCH_SIZE=128          # Global batch size across all GPUs
MICRO_BATCH=4           # Per-GPU batch size (128 / 4 GPUs = 32 per GPU, with grad accum)
MAX_LENGTH=3072         # Reduced from 4096 to save memory
LR=5e-6
LORA_RANK=16            # Full rank for quality
LORA_ALPHA=8

echo "=========================================="
echo "Text2Cypher SFT Training (L40S Configuration)"
echo "=========================================="
echo "Hardware: 4x NVIDIA L40S (48GB each)"
echo "Model: $MODEL_PATH"
echo "Train data: $TRAIN_DATA"
echo "Val data: $VAL_DATA"
echo "Output: $OUTPUT_DIR"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Epochs: $EPOCHS"
echo "Global batch size: $BATCH_SIZE"
echo "Micro batch per GPU: $MICRO_BATCH"
echo "Max sequence length: $MAX_LENGTH"
echo "Learning rate: $LR"
echo "LoRA rank: $LORA_RANK"
echo "=========================================="
echo ""
echo "Memory-safe configuration:"
echo "  - Gradient checkpointing: ENABLED"
echo "  - Max length: $MAX_LENGTH tokens (reduced for safety)"
echo "  - Expected GPU memory: ~40-42GB per GPU"
echo "=========================================="
echo ""

python -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=4 \
    train_text2cypher_sft.py \
    model.partial_pretrain="$MODEL_PATH" \
    model.trust_remote_code=true \
    model.enable_gradient_checkpointing=true \
    model.lora_rank=$LORA_RANK \
    model.lora_alpha=$LORA_ALPHA \
    trainer.total_epochs=$EPOCHS \
    data.train_batch_size=$BATCH_SIZE \
    data.micro_batch_size_per_gpu=$MICRO_BATCH \
    data.max_length=$MAX_LENGTH \
    data.truncation=right \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$VAL_DATA" \
    trainer.default_local_dir="$OUTPUT_DIR" \
    trainer.logger='["console", "tensorboard"]' \
    trainer.project_name=text2cypher-sft-l40s \
    optim.lr=$LR \
    trainer.save_freq=1

echo ""
echo "=========================================="
echo "Training complete!"
echo "Checkpoints saved to: $OUTPUT_DIR"
echo "=========================================="
echo ""
echo "To monitor GPU usage during training:"
echo "  watch -n 1 nvidia-smi"
echo ""
echo "To view TensorBoard logs:"
echo "  tensorboard --logdir $OUTPUT_DIR/tensorboard"
echo "=========================================="

