#!/bin/bash
#
# SFT Training Script for Text2Cypher Agent
# Optimized for 2x H100 GPUs (80GB each) with FSDP + LoRA
#

# Set CUDA memory configuration for better memory management
# Use PYTORCH_ALLOC_CONF (new) instead of PYTORCH_CUDA_ALLOC_CONF (deprecated)
export PYTORCH_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512

# Use 2 H100 GPUs
export CUDA_VISIBLE_DEVICES=0,1

# Model path (local)
MODEL_PATH="/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/models/qwen2.5-coder-14b"

# Data paths
TRAIN_DATA="sft_data/text2cypher_train.parquet"
VAL_DATA="sft_data/text2cypher_val.parquet"

# Output directory
OUTPUT_DIR="outputs/text2cypher_sft"

# Training configuration optimized for 2x H100 (80GB each)
EPOCHS=3
BATCH_SIZE=256          # Increased for H100s (was 128)
MICRO_BATCH=8           # Increased for H100s (was 4)
MAX_LENGTH=4096         # Keep full length with H100s
LR=5e-6
LORA_RANK=32            # Keep full rank with H100s
LORA_ALPHA=16

echo "=========================================="
echo "Text2Cypher SFT Training"
echo "=========================================="
echo "Model: $MODEL_PATH"
echo "Train data: $TRAIN_DATA"
echo "Val data: $VAL_DATA"
echo "Output: $OUTPUT_DIR"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Epochs: $EPOCHS"
echo "Batch size: $BATCH_SIZE"
echo "Micro batch: $MICRO_BATCH"
echo "Max length: $MAX_LENGTH"
echo "Learning rate: $LR"
echo "LoRA rank: $LORA_RANK"
echo "=========================================="

python -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=2 \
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
    trainer.project_name=text2cypher-sft \
    optim.lr=$LR \
    trainer.save_freq=1

echo ""
echo "=========================================="
echo "Training complete!"
echo "Checkpoints saved to: $OUTPUT_DIR"
echo "=========================================="

