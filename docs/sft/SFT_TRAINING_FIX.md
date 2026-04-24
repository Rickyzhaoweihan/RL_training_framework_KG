# SFT Training Fix - Critical Updates

## Problem Diagnosis

### Previous Training Results (FAILED):
```
Epoch 1: Loss = 2.5954
Epoch 2: Loss = 2.5869 (↓ 0.3% improvement)
Epoch 3: Loss = 2.5917 (↑ increased!)
Best Loss: 2.5869
```

**Status**: ❌ **Model did NOT learn** - loss barely changed from initialization

### Root Causes:
1. **Learning rate TOO LOW**: 5e-6 is 10x too small for LoRA fine-tuning
2. **SGD optimizer**: Less effective than AdamW for transformers
3. **Only 3 epochs**: Not enough to see convergence
4. **Small LoRA rank**: 16 may be insufficient for complex Cypher generation

## Data Quality Check ✅

**Dataset**: `sft_data/text2cypher_train.parquet`
- **Size**: 1,080 samples
- **Format**: Correct (system/user/assistant messages)
- **Content**: High-quality Text2Cypher examples with schema
- **Quality**: ✅ **GOOD** - data is not the problem

Sample:
```
System: Generate Cypher statement... [schema rules]
User: Which distinct open chromatin regions (OCRs) are located within genes on chromosome 2?
Assistant: MATCH (ocr:OCR)-[:OCR_locate_in]->(g:gene {chr: '2'}) WITH DISTINCT ocr LIMIT 1000 RETURN collect(ocr) AS Nodes
```

## Changes Applied

### 1. Learning Rate (CRITICAL):
```bash
# Before:
LR=5e-6

# After:
LR=5e-5  # 10x higher - standard for LoRA fine-tuning
```

### 2. Optimizer:
```python
# Before:
optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

# After:
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=args.lr,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01
)
```

**Why**: AdamW is the standard optimizer for transformer fine-tuning, with adaptive learning rates per parameter.

### 3. LoRA Configuration:
```bash
# Before:
LORA_RANK=16
LORA_ALPHA=8

# After:
LORA_RANK=32    # 2x capacity
LORA_ALPHA=16   # Standard ratio (rank/2)
```

### 4. Training Duration:
```bash
# Before:
EPOCHS=3

# After:
EPOCHS=5  # More epochs to see convergence
```

## Expected Results

With these changes, you should see:

### Good Training Curve:
```
Epoch 1: Loss = 2.5-2.7  (baseline)
Epoch 2: Loss = 1.8-2.0  (↓ 30% improvement)
Epoch 3: Loss = 1.3-1.5  (↓ 50% total)
Epoch 4: Loss = 1.0-1.2  (↓ 60% total)
Epoch 5: Loss = 0.8-1.0  (↓ 65% total) ✅ GOOD!
```

### Success Criteria:
- ✅ **Loss < 1.5** by epoch 3
- ✅ **Loss < 1.0** by epoch 5
- ✅ **Steady decrease** each epoch
- ✅ **No increase** in loss

## How to Run

```bash
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
bash train_simple_h100.sh
```

## Monitoring

Watch for these in the output:

```
[Epoch 1/5] Step 50/360 - Loss: 2.3456, Avg Loss: 2.4123
[Epoch 1/5] Step 100/360 - Loss: 2.1234, Avg Loss: 2.2567
...

================================================================================
EPOCH 1/5 SUMMARY
================================================================================
Average Loss: 2.1234
✓ New best loss!
================================================================================
```

**If loss is decreasing steadily → Training is working! ✅**

## Comparison to Plan.md

From `plan.md` Phase 1 (SFT Pre-Training):
```python
config.model.lora_rank = 32          # ✅ Now matches
config.trainer.total_epochs = 3      # ✅ Increased to 5
config.data.train_batch_size = 128   # ⚠️ Effective batch = 3 (3 GPUs × 1)
```

**Status**: Now aligned with plan expectations for SFT pre-training.

## Next Steps

1. **Run the updated training** (should take ~2-3 hours)
2. **Check final loss** in `outputs/sft_simple_h100/training_history.json`
3. **If loss < 1.0**: ✅ Proceed to RL training (Phase 2 of plan.md)
4. **If loss > 1.5**: Increase learning rate to 1e-4 and retrain

## Memory Usage

With these settings on 3x H100:
- **Model**: ~28 GB per GPU
- **Activations**: ~15-20 GB per GPU
- **Optimizer (AdamW)**: ~200 MB per GPU (LoRA only)
- **Total**: ~48-50 GB per GPU ✅ Safe on 80GB H100

## Files Modified

1. `train_sft_simple.py` - Changed optimizer from SGD to AdamW
2. `train_simple_h100.sh` - Updated LR, LoRA rank, epochs

---

**Summary**: The previous training failed because the learning rate was 10x too low. With these fixes, the model should learn properly and achieve loss < 1.0 by epoch 5.

