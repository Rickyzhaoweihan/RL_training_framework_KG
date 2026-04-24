# SLURM SBATCH Training Guide

## Quick Start

### Step 1: Prepare Data
```bash
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
python prepare_text2cypher_sft_data.py
```

### Step 2: Submit Job

**For 2x H100 GPUs:**
```bash
sbatch submit_sft_h100.sbatch
```

**For 4x L40S GPUs:**
```bash
sbatch submit_sft_l40s.sbatch
```

## Monitor Job

### Check Job Status
```bash
squeue -u $USER
```

### View Live Output
```bash
# For H100
tail -f logs/sft_training_<JOB_ID>.out

# For L40S
tail -f logs/sft_training_l40s_<JOB_ID>.out
```

### View Errors
```bash
# For H100
tail -f logs/sft_training_<JOB_ID>.err

# For L40S
tail -f logs/sft_training_l40s_<JOB_ID>.err
```

### Cancel Job
```bash
scancel <JOB_ID>
```

## Configuration Details

### H100 Configuration (`submit_sft_h100.sbatch`)
- **Account**: drjieliu
- **Partition**: drjieliu-h100
- **GPUs**: 2x H100 (80GB each)
- **CPUs**: 32
- **Memory**: 300GB
- **Time Limit**: 10 hours
- **Batch Size**: 128 (global)
- **Micro Batch**: 4 per GPU
- **Max Length**: 3072 tokens
- **Output**: `outputs/text2cypher_sft_h100/`

### L40S Configuration (`submit_sft_l40s.sbatch`)
- **Account**: drjieliu
- **Partition**: drjieliu-h100
- **GPUs**: 4x L40S (48GB each)
- **CPUs**: 32
- **Memory**: 300GB
- **Time Limit**: 10 hours
- **Batch Size**: 128 (global)
- **Micro Batch**: 4 per GPU
- **Max Length**: 3072 tokens
- **Output**: `outputs/text2cypher_sft_l40s/`

## Expected Training Time

- **H100 (2 GPUs)**: ~4-5 hours for 3 epochs
- **L40S (4 GPUs)**: ~5-6 hours for 3 epochs

## Outputs

After training completes, you'll find:

```
outputs/text2cypher_sft_h100/  (or text2cypher_sft_l40s/)
├── checkpoint_epoch_1/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── ...
├── checkpoint_epoch_2/
├── checkpoint_epoch_3/          # Best checkpoint
└── tensorboard/
```

## View TensorBoard

After job starts:
```bash
# SSH tunnel to your local machine
ssh -L 6006:localhost:6006 user@login-node

# On the compute node (in the job)
tensorboard --logdir outputs/text2cypher_sft_h100/tensorboard --port 6006
```

Then open: http://localhost:6006

## Troubleshooting

### Job Pending
```bash
# Check why job is pending
squeue -u $USER --start
```

### Out of Memory
If you see OOM errors in the error log:
1. Edit the sbatch file
2. Reduce `MICRO_BATCH` from 4 to 2
3. Reduce `MAX_LENGTH` from 3072 to 2048
4. Resubmit

### Job Failed to Start
Check the error log:
```bash
cat logs/sft_training_<JOB_ID>.err
```

Common issues:
- Conda environment not activated → Check `source ~/.bashrc` works
- Data files missing → Run `prepare_text2cypher_sft_data.py` first
- Model not found → Check model path exists

## Interactive Testing (Before Submitting)

Test your setup interactively first:

```bash
srun --account=drjieliu \
     --partition=drjieliu-h100 \
     --gres=gpu:2 \
     --cpus-per-task=32 \
     --mem=300G \
     --time=1:00:00 \
     --pty bash -l

# Then manually run the commands from the sbatch script
conda activate rllm
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
# ... test your setup
```

## Useful SLURM Commands

```bash
# View all your jobs
squeue -u $USER

# View detailed job info
scontrol show job <JOB_ID>

# View job efficiency after completion
seff <JOB_ID>

# View account usage
sacct -u $USER --format=JobID,JobName,Partition,State,Elapsed,MaxRSS

# Cancel all your jobs
scancel -u $USER
```

## Files Created

- `submit_sft_h100.sbatch` - SLURM script for 2x H100
- `submit_sft_l40s.sbatch` - SLURM script for 4x L40S
- `logs/` - Job output and error logs
- `outputs/text2cypher_sft_h100/` - H100 training outputs
- `outputs/text2cypher_sft_l40s/` - L40S training outputs

