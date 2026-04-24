#!/bin/bash
# Launch collaborative multi-agent RL training
#
# Usage:
#   bash scripts/launch_training.sh
#
# Environment variables:
#   CUDA_VISIBLE_DEVICES: GPU devices to use (default: 0,1,2,3,4,5)
#   NUM_EPOCHS: Number of training epochs (default: 45)
#   QUESTIONS_PER_EPOCH: Questions per epoch (default: 512)

set -e  # Exit on error

# Configuration
PROJECT_ROOT="/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training"
SCHEMA_PATH="${PROJECT_ROOT}/legacy/PankBaseAgent/schemas/kg_schema copy.json"
VAL_QUESTIONS="${PROJECT_ROOT}/data/processed/fixed_val_questions.json"
CHECKPOINT_DIR="${PROJECT_ROOT}/outputs/checkpoints"
LOG_DIR="${PROJECT_ROOT}/outputs/logs"
CONFIG_PATH="${PROJECT_ROOT}/rl_implementation/config/ppo_collaborative.yaml"

# Training parameters
NUM_EPOCHS=${NUM_EPOCHS:-45}
QUESTIONS_PER_EPOCH=${QUESTIONS_PER_EPOCH:-512}
EXPERIMENT_NAME="pankllm_rl_training_$(date +%Y%m%d_%H%M%S)"

# GPU configuration
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}
export TOKENIZERS_PARALLELISM=true
export NCCL_DEBUG=WARN

# Create output directories
mkdir -p "${CHECKPOINT_DIR}"
mkdir -p "${LOG_DIR}"

# Print configuration
echo "============================================================"
echo "Collaborative Multi-Agent RL Training"
echo "============================================================"
echo "Project Root: ${PROJECT_ROOT}"
echo "Schema Path: ${SCHEMA_PATH}"
echo "Validation Questions: ${VAL_QUESTIONS}"
echo "Checkpoint Dir: ${CHECKPOINT_DIR}"
echo "Log Dir: ${LOG_DIR}"
echo "Config: ${CONFIG_PATH}"
echo "Experiment: ${EXPERIMENT_NAME}"
echo "Epochs: ${NUM_EPOCHS}"
echo "Questions/Epoch: ${QUESTIONS_PER_EPOCH}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "============================================================"
echo ""

# Check if schema file exists
if [ ! -f "${SCHEMA_PATH}" ]; then
    echo "ERROR: Schema file not found: ${SCHEMA_PATH}"
    exit 1
fi

# Check if config file exists
if [ ! -f "${CONFIG_PATH}" ]; then
    echo "ERROR: Config file not found: ${CONFIG_PATH}"
    exit 1
fi

# Create validation questions file if it doesn't exist
if [ ! -f "${VAL_QUESTIONS}" ]; then
    echo "WARNING: Validation questions file not found: ${VAL_QUESTIONS}"
    echo "Creating placeholder validation file..."
    mkdir -p "$(dirname ${VAL_QUESTIONS})"
    echo '{"questions": ["Sample validation question 1", "Sample validation question 2"]}' > "${VAL_QUESTIONS}"
fi

# Launch training
echo "Starting training..."
echo ""

cd "${PROJECT_ROOT}"

python -m rl_implementation.training.train_collaborative_system \
    --config "${CONFIG_PATH}" \
    --schema_path "${SCHEMA_PATH}" \
    --val_questions "${VAL_QUESTIONS}" \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --log_dir "${LOG_DIR}" \
    --experiment_name "${EXPERIMENT_NAME}" \
    --num_epochs "${NUM_EPOCHS}" \
    --questions_per_epoch "${QUESTIONS_PER_EPOCH}" \
    2>&1 | tee "${LOG_DIR}/${EXPERIMENT_NAME}.log"

EXIT_CODE=$?

echo ""
echo "============================================================"
if [ $EXIT_CODE -eq 0 ]; then
    echo "Training completed successfully!"
else
    echo "Training failed with exit code: $EXIT_CODE"
fi
echo "Logs saved to: ${LOG_DIR}/${EXPERIMENT_NAME}.log"
echo "Checkpoints saved to: ${CHECKPOINT_DIR}"
echo "============================================================"

exit $EXIT_CODE

