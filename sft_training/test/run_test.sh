#!/bin/bash
#
# Run SFT Model Test
#

set -e

cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training

echo "=========================================="
echo "Testing SFT Model"
echo "=========================================="
echo ""
echo "This will test if your model fulfills plan.md Phase 1 requirements:"
echo "  ✓ Generate valid Cypher queries"
echo "  ✓ Follow schema constraints"
echo "  ✓ Use correct syntax"
echo "  ✓ Handle different query types"
echo ""
echo "Running tests..."
echo ""

# Activate conda environment and run test
conda run -n vllm python test_sft_model.py \
    --checkpoint outputs/sft_simple_h100/checkpoint_epoch_5 \
    --base_model models/qwen2.5-coder-14b

echo ""
echo "=========================================="
echo "Test complete!"
echo "Check outputs/sft_simple_h100/test_results.json for details"
echo "=========================================="

