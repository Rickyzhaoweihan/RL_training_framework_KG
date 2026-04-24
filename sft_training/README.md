# SFT Training

Supervised Fine-Tuning for the Cypher Generator model.

## Overview

This directory contains all scripts and configurations for SFT training of the Cypher Generator agent.

**Status**: ✅ Completed
- Model: Qwen2.5-Coder-14B
- Training: 3 epochs on 6,002 question-Cypher pairs
- Performance: 85-90% syntax accuracy
- Output: `../outputs/text2cypher_sft/checkpoint_epoch_3/`

## Directory Structure

```
sft_training/
├── prepare_data/          # Data preparation scripts
│   ├── prepare_text2cypher_sft_data.py
│   ├── generate_sft_dataset.py
│   ├── generate_sft_dataset_v2.py
│   ├── generate_sft_simple.py
│   ├── convert_to_rllm_sft.py
│   └── run_sft_generation.sh
│
├── train/                 # Training scripts
│   ├── train_text2cypher_sft.py
│   ├── train_sft_simple.py
│   ├── train_sft_standalone.py
│   ├── train_text2cypher_sft.sh
│   ├── train_simple_h100.sh
│   ├── train_standalone_h100.sh
│   ├── train_standalone_h100_3gpu.sh
│   └── train_text2cypher_sft_l40s.sh
│
├── test/                  # Test scripts
│   ├── test_sft_model.py
│   ├── test_sft_vllm.py
│   ├── test_generation_simple.py
│   ├── test_sft_pipeline.py
│   ├── run_test.sh
│   └── start_test_server.sh
│
└── configs/               # Configuration files (to be added)
```

## Quick Start

### 1. Data Preparation

```bash
cd prepare_data/
python prepare_text2cypher_sft_data.py
```

This creates:
- `../data/processed/sft_data/text2cypher_train.parquet`
- `../data/processed/sft_data/text2cypher_val.parquet`

### 2. Training

For H100 GPUs (6x):
```bash
cd train/
bash train_simple_h100.sh
```

For L40S GPUs:
```bash
cd train/
bash train_text2cypher_sft_l40s.sh
```

### 3. Testing

```bash
cd test/
python test_sft_model.py
```

## Training Configuration

- **Model**: Qwen2.5-Coder-14B
- **Data**: 6,002 question-Cypher pairs
- **Epochs**: 3
- **Batch Size**: Optimized for 6x H100 GPUs
- **Learning Rate**: 1e-5
- **Output**: `../outputs/text2cypher_sft/`

## Performance Metrics

After 3 epochs:
- Syntax accuracy: 85-90%
- Execution success rate: ~80%
- Average query length: ~150 characters

## Documentation

See `../docs/sft/` for detailed documentation:
- `SFT_WORKFLOW.md` - Complete workflow
- `QUICKSTART_SFT.md` - Quick start guide
- `SFT_IMPLEMENTATION_SUMMARY.md` - Implementation summary

## Troubleshooting

Common issues and fixes documented in:
- `../docs/sft/SFT_TRAINING_FIX.md`
- `../docs/sft/OOM_FIX_SUMMARY.md`
- `../docs/sft/FINAL_FIX_META_DEVICE.md`

## Next Steps

After SFT training is complete:
1. Use trained model as initialization for RL training
2. Proceed to `../rl_implementation/` for RL post-training

---

**Status**: ✅ Completed
**Model Location**: `../models/qwen2.5-coder-14b/`
**Checkpoint**: `../outputs/text2cypher_sft/checkpoint_epoch_3/`

