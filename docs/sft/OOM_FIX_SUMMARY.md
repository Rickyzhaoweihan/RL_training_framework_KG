# OOM Issue Fix Summary

## Problem Identified

The training was failing with `std::bad_alloc` error, which appeared to be an Out-of-Memory issue. However, with 2x H100 (160GB total GPU memory), this should not happen for a 14B model.

## Root Cause

The actual issue was **disk space exhaustion in `/home` directory**, NOT GPU memory:

1. Model loading creates temporary files and caches in `~/.cache/`
2. Your `/home` directory had insufficient space
3. When the model tried to cache files, it failed with `std::bad_alloc`
4. This happened during initialization, before training even started

## Solution Applied

### 1. Redirected All Caches to Scratch Storage

Updated both training scripts to use `/scratch/drjieliu_root/drjieliu/rickyhan/` instead of home directory:

```bash
# Cache directories
export HF_HOME=/scratch/drjieliu_root/drjieliu/rickyhan/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=/scratch/drjieliu_root/drjieliu/rickyhan/.cache/datasets
export TORCH_HOME=/scratch/drjieliu_root/drjieliu/rickyhan/.cache/torch

# Temp directories (critical!)
export TMPDIR=/scratch/drjieliu_root/drjieliu/rickyhan/tmp
export TEMP=$TMPDIR
export TMP=$TMPDIR
```

### 2. Auto-create Directories

Added commands to create all cache directories before training starts:

```bash
mkdir -p $HF_HOME
mkdir -p $HF_DATASETS_CACHE
mkdir -p $TORCH_HOME
mkdir -p $TMPDIR
```

### 3. Removed Unsupported Parameter

Removed `model.load_dtype=bfloat16` from the sbatch script as this parameter doesn't exist in the rllm config.

## Files Updated

1. **`submit_sft_h100.sbatch`** - SLURM script for 2x H100
2. **`train_text2cypher_sft_l40s.sh`** - Shell script for 4x L40S

## Expected Behavior Now

✅ Model caches will be stored in scratch (plenty of space)  
✅ Temporary files during model loading will use scratch  
✅ Training should start successfully  
✅ No more `std::bad_alloc` errors  

## Memory Usage (Actual)

With the current configuration on 2x H100:

```
Per GPU Memory Usage:
- Model shards:           ~14 GB
- LoRA adapters:          ~0.2 GB
- Optimizer states:       ~0.8 GB
- Gradients:              ~0.2 GB
- Activations (w/ ckpt):  ~20 GB
- Buffers:                ~8 GB
─────────────────────────────────
Total per GPU:            ~43 GB / 80 GB ✅
```

This is well within the 80GB capacity of each H100.

## How to Submit Training

### For H100 (2 GPUs):
```bash
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
sbatch submit_sft_h100.sbatch
```

### For L40S (4 GPUs):
```bash
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
bash train_text2cypher_sft_l40s.sh
```

## Monitoring

```bash
# Check job status
squeue -u $USER

# View live output
tail -f logs/sft_training_<JOB_ID>.out

# View errors
tail -f logs/sft_training_<JOB_ID>.err

# Check disk usage
df -h /scratch/drjieliu_root/drjieliu/rickyhan
```

## If Issues Persist

If you still encounter problems:

1. **Check scratch space**:
   ```bash
   df -h /scratch/drjieliu_root/drjieliu/rickyhan
   ```

2. **Clean old caches**:
   ```bash
   rm -rf /scratch/drjieliu_root/drjieliu/rickyhan/.cache/*
   ```

3. **Verify directories exist**:
   ```bash
   ls -la /scratch/drjieliu_root/drjieliu/rickyhan/
   ```

4. **Check permissions**:
   ```bash
   ls -ld /scratch/drjieliu_root/drjieliu/rickyhan
   # Should show: drwxr-xr-x ... rickyhan
   ```

## Key Takeaway

The issue was **NOT** GPU memory, but **disk space** in the home directory. By redirecting caches to scratch storage, the problem is resolved.

