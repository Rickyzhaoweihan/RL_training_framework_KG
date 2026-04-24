#!/bin/bash
#SBATCH --job-name=text2cypher_sft
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-h100
#SBATCH --output=logs/sft_training_%j.out
#SBATCH --error=logs/sft_training_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:2
#SBATCH --mem=300G
#SBATCH --time=10:00:00

# Print job information
echo "=========================================="
echo "SLURM Job Information"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "=========================================="
echo ""

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate conda environment
echo "Activating conda environment: rllm"
source ~/.bashrc
conda activate rllm

# Verify conda environment
echo "Python path: $(which python)"
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"
echo ""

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

# Set environment variables
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NCCL_P2P_DISABLE=1
export CUDA_VISIBLE_DEVICES=0,1

# Change to project directory
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training

# Model and data paths
MODEL_PATH="/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/models/qwen2.5-coder-14b"
TRAIN_DATA="sft_data/text2cypher_train.parquet"
VAL_DATA="sft_data/text2cypher_val.parquet"
OUTPUT_DIR="outputs/text2cypher_sft_h100"

# Training configuration (conservative for stability)
EPOCHS=3
BATCH_SIZE=128
MICRO_BATCH=4
MAX_LENGTH=3072
LR=5e-6
LORA_RANK=32
LORA_ALPHA=16

echo "=========================================="
echo "Text2Cypher SFT Training Configuration"
echo "=========================================="
echo "Hardware: 2x NVIDIA H100 (80GB each)"
echo "Model: $MODEL_PATH"
echo "Train data: $TRAIN_DATA"
echo "Val data: $VAL_DATA"
echo "Output: $OUTPUT_DIR"
echo "Epochs: $EPOCHS"
echo "Global batch size: $BATCH_SIZE"
echo "Micro batch per GPU: $MICRO_BATCH"
echo "Max sequence length: $MAX_LENGTH"
echo "Learning rate: $LR"
echo "LoRA rank: $LORA_RANK"
echo "=========================================="
echo ""

# Check if data exists
if [ ! -f "$TRAIN_DATA" ]; then
    echo "ERROR: Training data not found: $TRAIN_DATA"
    echo "Please run: python prepare_text2cypher_sft_data.py"
    exit 1
fi

if [ ! -f "$VAL_DATA" ]; then
    echo "ERROR: Validation data not found: $VAL_DATA"
    echo "Please run: python prepare_text2cypher_sft_data.py"
    exit 1
fi

# Check if model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: Model not found: $MODEL_PATH"
    exit 1
fi

echo "Starting training at $(date)"
echo ""

# Run training with torch distributed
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
    trainer.project_name=text2cypher-sft-h100 \
    optim.lr=$LR \
    trainer.save_freq=1

# Capture exit code
EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "Training completed successfully!"
    echo "Checkpoints saved to: $OUTPUT_DIR"
else
    echo "Training failed with exit code: $EXIT_CODE"
    echo "Check logs for details: logs/sft_training_${SLURM_JOB_ID}.err"
fi
echo "End Time: $(date)"
echo "=========================================="

exit $EXIT_CODE

