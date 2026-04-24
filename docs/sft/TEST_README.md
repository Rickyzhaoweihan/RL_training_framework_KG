# SFT Model Testing

## Purpose

Test if your SFT model fulfills **plan.md Phase 1** requirements:
- ✅ Generate valid Cypher queries from natural language
- ✅ Follow Neo4j schema constraints
- ✅ Use correct syntax (relationship variables, DISTINCT, etc.)
- ✅ Handle different query types (1-hop, 2-hop, aggregations, etc.)

## Quick Start

```bash
cd /nfs/turbo/umms-drjieliu/usr/rickyhan/rllm/examples/PanKLLM_RL_post-training
bash run_test.sh
```

## What It Tests

### 20 Test Questions Covering:

1. **Simple 1-hop queries** (3 questions)
   - "What genes are located on chromosome 1?"
   - "Which genes have the name INS?"

2. **2-hop traversals** (3 questions)
   - "Which genes regulate INS?"
   - "What genes does FOXP3 regulate?"

3. **Cell type queries** (3 questions)
   - "What cell types express FOXP3?"
   - "Which genes are differentially expressed in beta cells?"

4. **Gene Ontology** (2 questions)
   - "What Gene Ontology terms are associated with INS?"

5. **Disease queries** (2 questions)
   - "What genes are effector genes of type 1 diabetes?"

6. **SNP queries** (2 questions)
   - "What SNPs are QTLs for INS?"

7. **OCR queries** (2 questions)
   - "What open chromatin regions are located in FOXP3?"

8. **Complex multi-hop** (3 questions)
   - "What genes regulate effector genes of type 1 diabetes?"

## Validation Checks

For each generated Cypher query:

### 1. Syntax Validation
- ✅ Has MATCH clause
- ✅ Has RETURN clause
- ✅ Relationships have variable names: `[r:regulation]` not `[:regulation]`
- ✅ Balanced parentheses and brackets

### 2. Schema Compliance
- ✅ Uses valid node types (gene, OCR, gene_ontology, disease, cell_type, snp)
- ✅ Uses valid relationship types (regulation, general_binding, etc.)
- ✅ Follows schema constraints

## Expected Output

```
================================================================================
SFT Model Test Suite
================================================================================
Checkpoint: outputs/sft_simple_h100/checkpoint_epoch_5
Base Model: models/qwen2.5-coder-14b
================================================================================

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

✓ Detailed results saved to: outputs/sft_simple_h100/test_results.json
```

## Scoring

| Score | Status | Meaning |
|-------|--------|---------|
| ≥ 90% | ✅ EXCELLENT | Exceeds plan.md requirements |
| ≥ 75% | ✅ GOOD | Meets plan.md requirements |
| ≥ 60% | ⚠️ ACCEPTABLE | Needs minor improvement |
| < 60% | ❌ POOR | Needs retraining |

## Output Files

1. **Console output**: Real-time test results
2. **test_results.json**: Detailed results for each question
   - Generated Cypher
   - Validation results
   - Issues found

## Manual Inspection

After running, check `outputs/sft_simple_h100/test_results.json`:

```json
{
  "summary": {
    "total_questions": 20,
    "syntax_valid": 19,
    "schema_valid": 18,
    "overall_score": 92.5
  },
  "results": [
    {
      "question": "What genes are located on chromosome 1?",
      "cypher": "MATCH (g:gene {chr: '1'}) RETURN g LIMIT 1000",
      "syntax_valid": true,
      "syntax_issues": [],
      "schema_valid": true,
      "schema_issues": []
    },
    ...
  ]
}
```

## Next Steps

### If Score ≥ 75%:
✅ **Proceed to plan.md Phase 2**: Core Agent Implementation
- Your model has learned Text2Cypher well
- Ready for RL training

### If Score < 75%:
⚠️ **Retrain with adjustments**:
- Increase learning rate further (1e-4)
- Train for more epochs (10)
- Check data quality

## Troubleshooting

### "Model not found"
```bash
# Check checkpoint exists
ls -lh outputs/sft_simple_h100/checkpoint_epoch_5/
```

### "CUDA out of memory"
```bash
# Edit test_sft_model.py line 45:
device_map="cpu"  # Instead of "auto"
```

### "Slow inference"
This is normal - generating 20 queries takes ~5-10 minutes on H100.

## Advanced: Test Against Real Database

To actually execute queries on Pankbase (optional):

```python
# Add to test_sft_model.py
from PankBaseAgent.utils import pankbase_api_query

def test_execution(cypher):
    try:
        result = pankbase_api_query(cypher)
        return True, result
    except Exception as e:
        return False, str(e)
```

---

**Summary**: This test verifies your SFT model learned Text2Cypher correctly and is ready for RL training as specified in plan.md Phase 1.

