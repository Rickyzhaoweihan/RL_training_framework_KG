#!/bin/bash
# Prerequisite checker for small-scale training test

set +e  # Don't exit on error, we want to check everything

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

PROJECT_ROOT="/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training"

cd "$PROJECT_ROOT" || exit 1

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Prerequisite Check${NC}"
echo -e "${BLUE}========================================${NC}"

CHECKS_PASSED=0
CHECKS_FAILED=0

# Function to check and report
check_item() {
    local name="$1"
    local result="$2"
    
    if [ "$result" -eq 0 ]; then
        echo -e "${GREEN}✓${NC} $name"
        ((CHECKS_PASSED++))
        return 0
    else
        echo -e "${RED}✗${NC} $name"
        ((CHECKS_FAILED++))
        return 1
    fi
}

# System checks
echo -e "\n${BLUE}=== System ===${NC}"

# Python version
PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
echo -e "Python: $PYTHON_VERSION"
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null
check_item "Python 3.11+" $?

# GPUs
GPU_COUNT=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
echo -e "GPUs: $GPU_COUNT"
[ "$GPU_COUNT" -ge 1 ]
check_item "GPU available" $?

# Disk space
DISK_AVAIL=$(df -h . | tail -1 | awk '{print $4}')
echo -e "Disk available: $DISK_AVAIL"
DISK_AVAIL_GB=$(df -BG . | tail -1 | awk '{print $4}' | sed 's/G//')
[ "$DISK_AVAIL_GB" -ge 100 ]
check_item "Disk space (>100GB)" $?

# Memory
MEM_AVAIL=$(free -h | grep Mem | awk '{print $7}')
echo -e "Memory available: $MEM_AVAIL"
MEM_AVAIL_GB=$(free -g | grep Mem | awk '{print $7}')
[ "$MEM_AVAIL_GB" -ge 10 ]
check_item "Memory (>10GB)" $?

# Python packages
echo -e "\n${BLUE}=== Python Packages ===${NC}"

packages=("ray" "torch" "transformers" "yaml" "requests" "numpy" "pandas")
for pkg in "${packages[@]}"; do
    python -c "import $pkg" 2>/dev/null
    check_item "$pkg" $?
done

# CUDA
python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null
check_item "PyTorch CUDA" $?

# rllm
python -c "import rllm" 2>/dev/null
check_item "rllm" $?

# File structure
echo -e "\n${BLUE}=== File Structure ===${NC}"

files=(
    "legacy/PankBaseAgent/schemas/kg_schema copy.json"
    "rl_implementation/config/training_config_test.yaml"
    "rl_implementation/config/ppo_collaborative.yaml"
    "rl_implementation/config/orchestrator_ppo.yaml"
    "rl_implementation/agents/cypher_generator_agent.py"
    "rl_implementation/agents/orchestrator_agent.py"
    "rl_implementation/environments/graph_reasoning_env.py"
    "rl_implementation/environments/neo4j_executor.py"
    "rl_implementation/rewards/cypher_reward.py"
    "rl_implementation/rewards/orchestrator_reward.py"
    "rl_implementation/training/train_collaborative_system.py"
    "rl_implementation/training/test_small_scale.py"
    "rl_implementation/training/utils/rllm_components.py"
)

for file in "${files[@]}"; do
    [ -f "$file" ]
    check_item "$file" $?
done

# Model files
echo -e "\n${BLUE}=== Model Files ===${NC}"

[ -d "models/qwen2.5-coder-14b" ] && [ -f "models/qwen2.5-coder-14b/config.json" ]
check_item "qwen2.5-coder-14b" $?

[ -d "models/qwen2.5-14b" ] && [ -f "models/qwen2.5-14b/config.json" ]
check_item "qwen2.5-14b" $?

# Configuration validation
echo -e "\n${BLUE}=== Configuration Validation ===${NC}"

# Check PPO config paths
grep -q "qwen2.5-coder-14b" rl_implementation/config/ppo_collaborative.yaml
check_item "Cypher model path in config" $?

grep -q "qwen2.5-14b" rl_implementation/config/orchestrator_ppo.yaml
check_item "Orchestrator model path in config" $?

grep -q "n_training_gpus_per_node: 6" rl_implementation/config/ppo_collaborative.yaml
check_item "GPU count in Cypher config" $?

grep -q "n_training_gpus_per_node: 6" rl_implementation/config/orchestrator_ppo.yaml
check_item "GPU count in Orchestrator config" $?

# Network connectivity
echo -e "\n${BLUE}=== Network ===${NC}"

# Neo4j API
if curl -s -m 10 -X POST https://nzi5e9mb0f.execute-api.us-east-1.amazonaws.com/production/pankgraph-neo4j \
    -H "Content-Type: application/json" \
    -d '{"query": "MATCH (n) RETURN count(n) LIMIT 1"}' | grep -q "result"; then
    check_item "Neo4j API accessible" 0
else
    check_item "Neo4j API accessible" 1
fi

# Permissions
echo -e "\n${BLUE}=== Permissions ===${NC}"

# Write access
TEST_DIR="outputs/test_permissions_$$"
mkdir -p "$TEST_DIR" 2>/dev/null && rmdir "$TEST_DIR" 2>/dev/null
check_item "Write access to outputs/" $?

# Read model files
[ -r "models/qwen2.5-14b/config.json" ]
check_item "Read access to model files" $?

# Summary
echo -e "\n${BLUE}========================================${NC}"
echo -e "${BLUE}Summary${NC}"
echo -e "${BLUE}========================================${NC}"

TOTAL=$((CHECKS_PASSED + CHECKS_FAILED))
echo -e "Passed: ${GREEN}$CHECKS_PASSED${NC}/$TOTAL"
echo -e "Failed: ${RED}$CHECKS_FAILED${NC}/$TOTAL"

if [ $CHECKS_FAILED -eq 0 ]; then
    echo -e "\n${GREEN}✅ All checks passed! Ready to run test.${NC}"
    echo -e "\nRun test with:"
    echo -e "  ${YELLOW}./scripts/run_test_small_scale.sh${NC}"
    echo -e "Or:"
    echo -e "  ${YELLOW}python -m rl_implementation.training.test_small_scale${NC}"
    exit 0
else
    echo -e "\n${RED}❌ Some checks failed. Please fix issues before running test.${NC}"
    echo -e "\nSee PRE_TEST_CHECKLIST.md for troubleshooting."
    exit 1
fi

