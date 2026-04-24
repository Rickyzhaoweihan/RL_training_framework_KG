#!/bin/bash
# Quick launcher for small-scale training test

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Project root
PROJECT_ROOT="/nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Small-Scale Training Test Launcher${NC}"
echo -e "${BLUE}========================================${NC}"

# Check if we're in the right directory
if [ ! -d "$PROJECT_ROOT" ]; then
    echo -e "${RED}Error: Project directory not found: $PROJECT_ROOT${NC}"
    exit 1
fi

cd "$PROJECT_ROOT"
echo -e "${GREEN}✓ Changed to project directory${NC}"

# Check conda environment
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo -e "${YELLOW}⚠ No conda environment active${NC}"
    echo -e "${YELLOW}  Activating vllm environment...${NC}"
    source ~/.bashrc
    conda activate vllm || {
        echo -e "${RED}Error: Failed to activate vllm environment${NC}"
        exit 1
    }
fi
echo -e "${GREEN}✓ Conda environment: $CONDA_DEFAULT_ENV${NC}"

# Check GPU availability
echo -e "\n${BLUE}Checking GPU availability...${NC}"
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}Error: nvidia-smi not found. CUDA not available?${NC}"
    exit 1
fi

GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
echo -e "${GREEN}✓ Found $GPU_COUNT GPUs${NC}"

if [ "$GPU_COUNT" -lt 1 ]; then
    echo -e "${RED}Error: No GPUs available${NC}"
    exit 1
fi

# Show GPU status
echo -e "\n${BLUE}GPU Status:${NC}"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader | \
    awk -F', ' '{printf "  GPU %s: %s (Util: %s%%, Mem: %s/%s MB)\n", $1, $2, $3, $4, $5}'

# Check Ray
echo -e "\n${BLUE}Checking Ray...${NC}"
if ray status &> /dev/null; then
    echo -e "${YELLOW}⚠ Ray cluster already running${NC}"
    echo -e "${YELLOW}  Stopping existing cluster...${NC}"
    ray stop || true
    sleep 2
fi
echo -e "${GREEN}✓ Ray ready${NC}"

# Parse arguments
SKIP_COMPONENT_TESTS=false
MONITOR=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-component-tests)
            SKIP_COMPONENT_TESTS=true
            shift
            ;;
        --monitor)
            MONITOR=true
            shift
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --skip-component-tests  Skip component tests"
            echo "  --monitor               Run with monitoring in background"
            echo "  --help                  Show this help message"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Build command
CMD="python -m rl_implementation.training.test_small_scale"
if [ "$SKIP_COMPONENT_TESTS" = true ]; then
    CMD="$CMD --skip-component-tests"
fi

# Run test
echo -e "\n${BLUE}========================================${NC}"
echo -e "${BLUE}Starting Test${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "Command: ${CMD}"
echo -e "${BLUE}========================================${NC}\n"

if [ "$MONITOR" = true ]; then
    echo -e "${YELLOW}Starting monitor in background...${NC}"
    python -m rl_implementation.training.monitor_test &
    MONITOR_PID=$!
    echo -e "${GREEN}✓ Monitor started (PID: $MONITOR_PID)${NC}"
    sleep 2
fi

# Run the test
$CMD
TEST_EXIT_CODE=$?

# Stop monitor if running
if [ "$MONITOR" = true ] && [ ! -z "$MONITOR_PID" ]; then
    echo -e "\n${YELLOW}Stopping monitor...${NC}"
    kill $MONITOR_PID 2>/dev/null || true
fi

# Report results
echo -e "\n${BLUE}========================================${NC}"
if [ $TEST_EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}✅ TEST PASSED${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo -e "\n${GREEN}Next steps:${NC}"
    echo -e "  1. Review logs: ${YELLOW}tail -100 test_small_scale.log${NC}"
    echo -e "  2. Check checkpoints: ${YELLOW}ls -lh outputs/checkpoints/test_small_scale/${NC}"
    echo -e "  3. Scale up to more questions if everything looks good"
else
    echo -e "${RED}❌ TEST FAILED${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo -e "\n${RED}Debugging:${NC}"
    echo -e "  1. Check logs: ${YELLOW}tail -100 test_small_scale.log${NC}"
    echo -e "  2. Look for errors: ${YELLOW}grep -i error test_small_scale.log${NC}"
    echo -e "  3. Review TEST_README.md for troubleshooting tips"
fi

exit $TEST_EXIT_CODE

