# Quick Start: Text2Cypher SFT Training

## TL;DR - Run These Commands

```bash
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training

# Step 1: Prepare data (takes ~30 seconds)
python prepare_text2cypher_sft_data.py

# Step 2: Run training (takes ~6-9 hours on 4x L40S)
bash train_text2cypher_sft.sh

# Step 3: Test the model
python test_sft_model.py --checkpoint outputs/text2cypher_sft/checkpoint_epoch_3
```

## What This Does

1. **Data Preparation**: Converts 6,002 Cypher examples into training format
2. **SFT Training**: Fine-tunes Qwen2.5-Coder-14B on Text2Cypher task
3. **Model Testing**: Validates the trained model on sample questions

## Expected Output

### After Step 1 (Data Preparation):
```
Loaded 6002 query examples
Created 6002 SFT examples
Train: 5402, Val: 600

Saved training data to: sft_data/text2cypher_train.parquet
Saved validation data to: sft_data/text2cypher_val.parquet
```

### During Step 2 (Training):
```
Epoch 1/3: [████████████████████] 100% | Loss: 1.234 | Time: 2h 15m
Epoch 2/3: [████████████████████] 100% | Loss: 0.876 | Time: 2h 18m
Epoch 3/3: [████████████████████] 100% | Loss: 0.654 | Time: 2h 20m

Training complete!
Checkpoints saved to: outputs/text2cypher_sft
```

### After Step 3 (Testing):
```
[Test 1/5]
Question: Find the gene named INS
Cypher:
MATCH (g:gene) WHERE g.name = 'INS'
WITH DISTINCT g LIMIT 1000
RETURN collect(g) AS Nodes
```

## Hardware Requirements

- **GPUs**: 4x NVIDIA L40S (48GB each)
- **RAM**: 64GB+ system memory
- **Disk**: 100GB free space for checkpoints
- **Time**: ~6-9 hours for full training

## Monitoring Training

### Check GPU Usage:
```bash
watch -n 1 nvidia-smi
```

### View Training Logs:
```bash
tail -f outputs/text2cypher_sft/train.log
```

### TensorBoard:
```bash
tensorboard --logdir outputs/text2cypher_sft/tensorboard --port 6006
```

Then open: http://localhost:6006

## Troubleshooting

### "Out of Memory" Error
```bash
# Edit train_text2cypher_sft.sh and reduce:
MICRO_BATCH=2  # Was 4
MAX_LENGTH=3072  # Was 4096
```

### "Data file not found"
```bash
# Re-run data preparation:
python prepare_text2cypher_sft_data.py
```

### "Model not found"
```bash
# Check model exists:
ls -lh models/qwen2.5-coder-14b/
```

## Next Steps

After SFT training completes:

1. **Test on real queries**: Use `test_sft_model.py --interactive`
2. **Deploy for inference**: Start vLLM server with trained model
3. **Proceed to RL training**: Follow `plan.md` Phase 2+

## File Outputs

```
outputs/text2cypher_sft/
├── checkpoint_epoch_1/          # After epoch 1
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── ...
├── checkpoint_epoch_2/          # After epoch 2
├── checkpoint_epoch_3/          # After epoch 3 (BEST)
├── tensorboard/                 # TensorBoard logs
└── train.log                    # Training logs
```

## Performance Expectations

After 3 epochs:
- ✅ Cypher syntax accuracy: ~85-90%
- ✅ Schema compliance: ~80-85%
- ✅ Valid queries: ~90-95%
- ⚠️ Semantic correctness: ~70-75% (will improve with RL)

The model learns:
- Correct Cypher syntax
- Schema structure (nodes, relationships)
- Basic query patterns
- WHERE clause usage

It still needs RL training for:
- Complex multi-hop reasoning
- Optimal query strategies
- Edge case handling
- Semantic understanding

