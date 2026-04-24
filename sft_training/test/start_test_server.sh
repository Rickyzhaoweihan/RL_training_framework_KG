#!/bin/bash
#
# Start vLLM Server for Testing
#

echo "=========================================="
echo "Starting vLLM Server for SFT Model Testing"
echo "=========================================="
echo ""
echo "This will start a vLLM inference server with your trained model"
echo "Server will run on: http://localhost:8000"
echo ""
echo "Press Ctrl+C to stop the server"
echo "=========================================="
echo ""

# Activate conda environment


# Start vLLM server
python -m vllm.entrypoints.openai.api_server \
    --model /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training/outputs/sft_simple_h100/checkpoint_epoch_5 \
    --port 8000 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --dtype bfloat16

