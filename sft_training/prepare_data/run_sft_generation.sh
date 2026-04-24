#!/bin/bash
# Complete SFT Data Generation Pipeline
# This script runs the entire pipeline from raw questions to SFT-ready dataset

set -e  # Exit on error

echo "================================================================================"
echo "SFT DATA GENERATION PIPELINE FOR TEXT2CYPHER"
echo "================================================================================"
echo ""

# Configuration
INPUT_FILE="synthetic_NL.json"
OUTPUT_DIR="sft_data"
VLLM_URL="http://localhost:8001/v1"
MODEL_NAME="qwen-judge"
MIN_SCORE=95
BATCH_SIZE=100

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Step 0: Test pipeline
echo "Step 0: Testing pipeline components..."
echo "--------------------------------------------------------------------------------"
python test_sft_pipeline.py

read -p "Did all tests pass? Continue with data generation? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborting. Please fix issues and try again."
    exit 1
fi

# Step 1: Test with small sample
echo ""
echo "Step 1: Testing with 100 questions..."
echo "--------------------------------------------------------------------------------"
python generate_sft_dataset.py \
    --input "$INPUT_FILE" \
    --output "$OUTPUT_DIR/sft_dataset_test.jsonl" \
    --limit 100 \
    --min-score "$MIN_SCORE" \
    --require-data \
    --save-all \
    --vllm-url "$VLLM_URL" \
    --model-name "$MODEL_NAME" \
    --batch-size 50

# Check test results
TEST_COUNT=$(wc -l < "$OUTPUT_DIR/sft_dataset_test.jsonl")
echo ""
echo "Test completed: $TEST_COUNT successful examples generated"

if [ "$TEST_COUNT" -lt 30 ]; then
    echo "WARNING: Success rate is low (<30%). Consider:"
    echo "  - Lowering --min-score to 70"
    echo "  - Checking vLLM server performance"
    echo "  - Reviewing error patterns in sft_dataset_test_all.jsonl"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Step 2: Generate full dataset
echo ""
echo "Step 2: Generating full dataset (this will take ~5-6 hours)..."
echo "--------------------------------------------------------------------------------"
echo "Processing all questions from $INPUT_FILE"
echo "Progress will be saved every $BATCH_SIZE questions"
echo "You can safely interrupt (Ctrl+C) and resume later"
echo ""

python generate_sft_dataset.py \
    --input "$INPUT_FILE" \
    --output "$OUTPUT_DIR/sft_dataset_full.jsonl" \
    --min-score "$MIN_SCORE" \
    --require-data \
    --save-all \
    --batch-size "$BATCH_SIZE" \
    --vllm-url "$VLLM_URL" \
    --model-name "$MODEL_NAME"

# Check results
FULL_COUNT=$(wc -l < "$OUTPUT_DIR/sft_dataset_full.jsonl")
echo ""
echo "Full dataset completed: $FULL_COUNT successful examples generated"

if [ "$FULL_COUNT" -lt 1000 ]; then
    echo "WARNING: Generated fewer than 1000 examples. This may not be enough for SFT."
    echo "Consider:"
    echo "  - Lowering --min-score"
    echo "  - Removing --require-data flag"
    echo "  - Generating more synthetic questions"
fi

# Step 3: Analyze results
echo ""
echo "Step 3: Analyzing results..."
echo "--------------------------------------------------------------------------------"

echo "Validation score distribution:"
cat "$OUTPUT_DIR/sft_dataset_full.jsonl" | jq -r .validation_score | sort -n | uniq -c | sort -rn

echo ""
echo "Error type distribution (from all attempts):"
cat "$OUTPUT_DIR/sft_dataset_full_all.jsonl" | jq -r .error_message | sort | uniq -c | sort -rn | head -10

echo ""
echo "Schema focus distribution:"
cat "$OUTPUT_DIR/sft_dataset_full.jsonl" | jq -r .schema_focus | sort | uniq -c | sort -rn | head -10

# Step 4: Convert to SFT format
echo ""
echo "Step 4: Converting to SFT conversation format..."
echo "--------------------------------------------------------------------------------"

python convert_to_rllm_sft.py \
    --input "$OUTPUT_DIR/sft_dataset_full.jsonl" \
    --output "$OUTPUT_DIR/sft_conversations.jsonl" \
    --format simple \
    --min-score "$MIN_SCORE" \
    --require-data

CONV_COUNT=$(wc -l < "$OUTPUT_DIR/sft_conversations.jsonl")
echo "Converted $CONV_COUNT examples to conversation format"

# Step 5: Split into train/val
echo ""
echo "Step 5: Splitting into train/val sets (90/10)..."
echo "--------------------------------------------------------------------------------"

python -c "
import json
import random
from pathlib import Path

# Load data
with open('$OUTPUT_DIR/sft_conversations.jsonl') as f:
    data = [json.loads(line) for line in f]

# Shuffle
random.seed(42)
random.shuffle(data)

# Split 90/10
split_idx = int(len(data) * 0.9)
train_data = data[:split_idx]
val_data = data[split_idx:]

# Save splits
with open('$OUTPUT_DIR/sft_train.jsonl', 'w') as f:
    for item in train_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

with open('$OUTPUT_DIR/sft_val.jsonl', 'w') as f:
    for item in val_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f'Train: {len(train_data)} examples')
print(f'Val: {len(val_data)} examples')
"

# Step 6: Sample review
echo ""
echo "Step 6: Sample review (5 random examples)..."
echo "--------------------------------------------------------------------------------"

shuf -n 5 "$OUTPUT_DIR/sft_train.jsonl" | jq -c '{question: .messages[0].content, cypher: .messages[1].content, score: .metadata.validation_score}'

# Summary
echo ""
echo "================================================================================"
echo "SFT DATA GENERATION COMPLETE"
echo "================================================================================"
echo ""
echo "Generated files:"
echo "  - $OUTPUT_DIR/sft_dataset_full.jsonl       (raw successful examples)"
echo "  - $OUTPUT_DIR/sft_dataset_full_all.jsonl   (all attempts including failures)"
echo "  - $OUTPUT_DIR/sft_conversations.jsonl      (conversation format)"
echo "  - $OUTPUT_DIR/sft_train.jsonl              (training set)"
echo "  - $OUTPUT_DIR/sft_val.jsonl                (validation set)"
echo ""
echo "Statistics:"
echo "  - Total successful examples: $FULL_COUNT"
echo "  - Training examples: $(wc -l < $OUTPUT_DIR/sft_train.jsonl)"
echo "  - Validation examples: $(wc -l < $OUTPUT_DIR/sft_val.jsonl)"
echo ""
echo "Next steps:"
echo "  1. Review sample examples: head -n 5 $OUTPUT_DIR/sft_train.jsonl | jq ."
echo "  2. Train Text2Cypher agent: python train_text2cypher_sft.py"
echo "  3. Evaluate on validation set"
echo "  4. Bootstrap: Use fine-tuned model to generate more data"
echo ""
echo "================================================================================"

