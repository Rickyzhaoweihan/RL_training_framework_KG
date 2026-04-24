#!/bin/bash
#SBATCH --job-name=pankllm_seq_test
#SBATCH --output=logs/seq_test_%j.out
#SBATCH --error=logs/seq_test_%j.err
#SBATCH --partition=spgpu
#SBATCH --nodes=1
#SBATCH --gpus=8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=01:00:00

# =============================================================================
# Sequential Training Test Script (Strategy 2)
# =============================================================================
# This script tests the collaborative multi-agent training with:
# - Sequential within-epoch updates
# - Model swapping between phases
# - 8 GPUs (4+4 for rollout, 8 for training)
# =============================================================================

set -e  # Exit on error

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=============================================="
echo "Sequential Training Test (Strategy 2)"
echo "=============================================="
echo "Project root: $PROJECT_ROOT"
echo "Date: $(date)"
echo "=============================================="

# Change to project directory
cd "$PROJECT_ROOT"

# Activate conda environment
echo ""
echo "[1/5] Activating conda environment..."
source ~/.bashrc
conda activate vllm
echo "Python: $(which python)"
echo "Python version: $(python --version)"

# Check GPU availability
echo ""
echo "[2/5] Checking GPU availability..."
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "Total GPUs available: $GPU_COUNT"

if [ "$GPU_COUNT" -lt 8 ]; then
    echo "WARNING: Expected 8 GPUs but found $GPU_COUNT"
    echo "Adjusting configuration for $GPU_COUNT GPUs..."
fi

# Set environment variables
echo ""
echo "[3/5] Setting environment variables..."
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=true
export NCCL_DEBUG=WARN
export RAY_DEDUP_LOGS=0  # Show all logs for debugging
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# Create output directories
echo ""
echo "[4/5] Creating output directories..."
mkdir -p outputs/checkpoints/test_small_scale
mkdir -p outputs/logs/test_small_scale
mkdir -p logs

# Run test
echo ""
echo "[5/5] Starting sequential training test..."
echo "=============================================="
echo ""

python -m rl_implementation.training.test_small_scale \
    --config rl_implementation/config/training_config_test.yaml

echo ""
echo "=============================================="
echo "Test completed at: $(date)"
echo "=============================================="

