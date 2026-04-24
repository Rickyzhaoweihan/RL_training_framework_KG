# How to Test Your SFT Model

## Problem

The direct testing approach (`test_sft_model.py`) causes OOM because it loads the full 14B model into memory.

## Solution: Use vLLM Server (Memory Efficient)

vLLM is much more memory efficient for inference and can handle the 14B model easily.

## Two-Step Process

### Step 1: Start vLLM Server (Terminal 1)

```bash
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
bash start_test_server.sh
```

Wait until you see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
```

**Keep this terminal open!** The server needs to stay running.

### Step 2: Run Tests (Terminal 2)

Open a new terminal and run:

```bash
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
conda activate rllm
python test_sft_vllm.py
```

## What You'll See

```
================================================================================
SFT Model Test Suite (vLLM-based)
================================================================================
✓ vLLM server is running

Testing 20 questions...

[1/20] Testing: What genes are located on chromosome 1?
  ✅ Cypher: MATCH (g:gene {chr: '1'}) RETURN g LIMIT 1000

[2/20] Testing: Which genes have the name INS?
  ✅ Cypher: MATCH (g:gene {name: 'INS'}) RETURN g

...

================================================================================
TEST RESULTS SUMMARY
================================================================================
Total Questions: 20
Syntax Valid: 19/20 (95.0%)
Schema Compliant: 18/20 (90.0%)

Overall Score: 92.5%
✅ EXCELLENT - Model exceeds expectations!
================================================================================
```

## Alternative: Use SLURM

If you want to run on a compute node:

```bash
# Terminal 1: Start server on compute node
srun --account=drjieliu --partition=drjieliu-h100 --gres=gpu:1 --cpus-per-task=16 --mem=100G --time=1:00:00 --pty bash start_test_server.sh

# Terminal 2: Run tests (on same node)
# Note the node name from Terminal 1 (e.g., lh0303)
ssh lh0303
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
conda activate rllm
python test_sft_vllm.py
```

## Troubleshooting

### "vLLM server is NOT running"

Make sure Step 1 is complete and the server started successfully. Check Terminal 1 for errors.

### "Connection refused"

The server takes ~1-2 minutes to load the model. Wait a bit longer and try again.

### "CUDA out of memory" in server

Reduce `--gpu-memory-utilization` in `start_test_server.sh`:
```bash
--gpu-memory-utilization 0.7  # Instead of 0.85
```

## Why This Works

| Approach | Memory Usage | Status |
|----------|--------------|--------|
| Direct loading | ~28GB model + ~20GB overhead = 48GB | ❌ OOM |
| vLLM server | ~28GB model + optimized inference | ✅ Works |

vLLM uses:
- PagedAttention for efficient memory
- Continuous batching
- Optimized CUDA kernels
- Much lower overhead than transformers library

## After Testing

1. **Stop the server**: Press `Ctrl+C` in Terminal 1
2. **Check results**: `outputs/sft_simple_h100/test_results.json`
3. **If score ≥ 75%**: ✅ Proceed to plan.md Phase 2 (RL training)
4. **If score < 75%**: ⚠️ Retrain with higher learning rate

---

**Summary**: Use vLLM server approach to avoid OOM. It's the standard way to run inference on large models efficiently.

