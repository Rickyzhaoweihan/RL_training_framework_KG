#!/bin/bash
#SBATCH --job-name=sft_h100_3gpu
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=10:00:00
#SBATCH --output=logs/sft_h100_3gpu_%j.out
#SBATCH --error=logs/sft_h100_3gpu_%j.err

# Create logs directory
mkdir -p logs

# Print job info
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "GPUs: 3x H100"
echo "Start Time: $(date)"
echo "=========================================="

# Load conda and activate environment
source ~/.bashrc
conda activate rllm

# Verify environment
echo "Python: $(which python)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"

# Change to working directory
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training

# Run the training script
bash train_standalone_h100_3gpu.sh

echo "=========================================="
echo "Job finished at: $(date)"
echo "=========================================="

