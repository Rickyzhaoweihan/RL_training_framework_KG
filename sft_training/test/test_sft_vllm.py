#!/usr/bin/env python3
"""
Test SFT Model using vLLM - Memory Efficient
Tests if the model fulfills plan.md Phase 1 requirements
"""
import json
import re
from pathlib import Path
import subprocess
import time


# Test questions covering different query types
TEST_QUESTIONS = [
    # Simple 1-hop queries
    "What genes are located on chromosome 1?",
    "Which genes have the name INS?",
    "What are the properties of gene FOXP3?",
    
    # 2-hop traversals
    "Which genes regulate INS?",
    "What genes does FOXP3 regulate?",
    "Which genes bind to IL2?",
    
    # Cell type queries
    "What cell types express FOXP3?",
    "Which genes are differentially expressed in beta cells?",
    "What is the expression level of INS in alpha cells?",
    
    # Gene Ontology
    "What Gene Ontology terms are associated with INS?",
    "Which genes have immune response annotations?",
    
    # Disease queries
    "What genes are effector genes of type 1 diabetes?",
    "Which genes are associated with type 1 diabetes?",
    
    # SNP queries
    "What SNPs are QTLs for INS?",
    "Which genes have SNP associations?",
    
    # OCR queries
    "What open chromatin regions are located in FOXP3?",
    "Which OCRs show activity in beta cells?",
    
    # Complex multi-hop
    "What genes regulate effector genes of type 1 diabetes?",
    "Which cell types express genes that regulate INS?",
]

SYSTEM_PROMPT = """Generate Cypher statement to query a biomedical graph database.
Use only the provided relationship types and properties in the schema.

CRITICAL RULES:
1. Every relationship MUST have a variable name: WRONG: [:regulation] RIGHT: [r:regulation]
2. Always use DISTINCT in collect() statements
3. Disease name: ALWAYS use 'type 1 diabetes' (lowercase, never T1D)
4. Name ALL variables in MATCH clause
5. Use WHERE constraints to filter results (by name, id, or properties)
6. Avoid unconstrained queries that return ALL nodes

Schema:
Node Types:
  gene: id, id_version, description, count, chr
  OCR: data_version, data_source
  gene_ontology: id, name, description
  disease: id, name
  cell_type: id, name
  snp: id, type

Relationship Types:
  general_binding: gene -> gene
  regulation: gene -> gene
  OCR_activity: open_chromatin_region -> cell_type
  function_annotation: gene -> gene_ontology
  effector_gene_of: gene -> disease
  expression_level_in: gene -> cell_type
  DEG_in: gene -> cell_type
  QTL_for: snp -> gene

Output only the Cypher query, no explanations."""


def validate_cypher_syntax(cypher):
    """Basic Cypher syntax validation"""
    issues = []
    
    if not re.search(r'\bMATCH\b', cypher, re.IGNORECASE):
        issues.append("Missing MATCH clause")
    
    if not re.search(r'\bRETURN\b', cypher, re.IGNORECASE):
        issues.append("Missing RETURN clause")
    
    # Check for relationship variable names
    relationships = re.findall(r'\[([^\]]+)\]', cypher)
    for rel in relationships:
        if ':' in rel and not re.match(r'^\w+:', rel):
            issues.append(f"Relationship missing variable name: [{rel}]")
    
    if cypher.count('(') != cypher.count(')'):
        issues.append("Unbalanced parentheses")
    
    if cypher.count('[') != cypher.count(']'):
        issues.append("Unbalanced brackets")
    
    return len(issues) == 0, issues


def check_schema_compliance(cypher):
    """Check if query uses valid schema elements"""
    issues = []
    
    # Valid node types (from kg_schema.json)
    valid_nodes = [
        'gene', 'coding_elements', 'OCR', 'open_chromatin_region',
        'gene_ontology', 'ontology', 'disease', 'cell_type', 
        'snp', 'variants', 'sequence_variant'
    ]
    
    # Valid relationships (from kg_schema.json)
    valid_rels = [
        'physical_interaction', 'OCR_locate_in', 'OCR_activity',
        'function_annotation', 'effector_gene_of', 'part_of_GWAS_signal',
        'expression_level_in', 'DEG_in', 'signal_COLOC_with', 'part_of_QTL_signal',
        # Legacy names from training data
        'general_binding', 'regulation', 'QTL_for'
    ]
    
    rel_matches = re.findall(r'\[[\w]*:(\w+)\]', cypher)
    for rel_type in rel_matches:
        if rel_type not in valid_rels:
            issues.append(f"Invalid relationship type: {rel_type}")
    
    return len(issues) == 0, issues


print("="*80)
print("SFT Model Test Suite (vLLM-based)")
print("="*80)
print("NOTE: This requires starting a vLLM server first!")
print("="*80)
print()
print("To start the server, run in another terminal:")
print()
print("  python -m vllm.entrypoints.openai.api_server \\")
print("    --model outputs/sft_simple_h100/checkpoint_epoch_5 \\")
print("    --port 8000 \\")
print("    --gpu-memory-utilization 0.9")
print()
print("="*80)
print()

# Check if server is running
try:
    import requests
    response = requests.get("http://localhost:8000/health", timeout=2)
    print("✓ vLLM server is running")
except:
    print("❌ vLLM server is NOT running!")
    print()
    print("Please start the server first (see instructions above)")
    print()
    exit(1)

print()
print(f"Testing {len(TEST_QUESTIONS)} questions...")
print()

# Run tests
results = []
syntax_valid = 0
schema_valid = 0

for i, question in enumerate(TEST_QUESTIONS, 1):
    print(f"[{i}/{len(TEST_QUESTIONS)}] Testing: {question}")
    
    # Call vLLM API
    try:
        import requests
        response = requests.post(
            "http://localhost:8000/v1/chat/completions",
            json={
                "model": "outputs/sft_simple_h100/checkpoint_epoch_5",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Question: {question}"}
                ],
                "max_tokens": 256,
                "temperature": 0.1
            },
            timeout=30
        )
        
        cypher = response.json()['choices'][0]['message']['content'].strip()
    except Exception as e:
        print(f"  ❌ Error: {e}")
        cypher = "ERROR"
    
    # Validate
    syntax_ok, syntax_issues = validate_cypher_syntax(cypher)
    schema_ok, schema_issues = check_schema_compliance(cypher)
    
    if syntax_ok:
        syntax_valid += 1
    if schema_ok:
        schema_valid += 1
    
    result = {
        'question': question,
        'cypher': cypher,
        'syntax_valid': syntax_ok,
        'syntax_issues': syntax_issues,
        'schema_valid': schema_ok,
        'schema_issues': schema_issues
    }
    results.append(result)
    
    # Print result
    status = "✅" if (syntax_ok and schema_ok) else "⚠️"
    print(f"  {status} Cypher: {cypher[:80]}...")
    if not syntax_ok:
        print(f"     Syntax issues: {', '.join(syntax_issues)}")
    if not schema_ok:
        print(f"     Schema issues: {', '.join(schema_issues)}")
    print()

# Summary
print("="*80)
print("TEST RESULTS SUMMARY")
print("="*80)
print(f"Total Questions: {len(TEST_QUESTIONS)}")
print(f"Syntax Valid: {syntax_valid}/{len(TEST_QUESTIONS)} ({syntax_valid/len(TEST_QUESTIONS)*100:.1f}%)")
print(f"Schema Compliant: {schema_valid}/{len(TEST_QUESTIONS)} ({schema_valid/len(TEST_QUESTIONS)*100:.1f}%)")

overall_score = (syntax_valid + schema_valid) / (2 * len(TEST_QUESTIONS)) * 100
print(f"\nOverall Score: {overall_score:.1f}%")

if overall_score >= 90:
    print("✅ EXCELLENT - Model exceeds expectations!")
elif overall_score >= 75:
    print("✅ GOOD - Model meets requirements")
elif overall_score >= 60:
    print("⚠️  ACCEPTABLE - Model needs improvement")
else:
    print("❌ POOR - Model needs retraining")

print("="*80)

# Save results
output_file = Path("outputs/sft_simple_h100/test_results.json")
with open(output_file, 'w') as f:
    json.dump({
        'summary': {
            'total_questions': len(TEST_QUESTIONS),
            'syntax_valid': syntax_valid,
            'schema_valid': schema_valid,
            'overall_score': overall_score
        },
        'results': results
    }, f, indent=2)

print(f"\n✓ Detailed results saved to: {output_file}")

# Show examples
print("\n" + "="*80)
print("SAMPLE OUTPUTS")
print("="*80)
for i in [0, 3, 9, 12]:
    r = results[i]
    print(f"\nQ: {r['question']}")
    print(f"A: {r['cypher']}")
    status = "✅ Valid" if r['syntax_valid'] and r['schema_valid'] else "⚠️ Issues"
    print(f"   {status}")

print("\n" + "="*80)

if overall_score >= 75:
    print("\n🎉 Model successfully fulfills plan.md Phase 1 requirements!")
else:
    print("\n⚠️  Model needs improvement before proceeding to Phase 2")

