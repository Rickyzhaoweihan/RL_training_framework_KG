#!/usr/bin/env python3
"""
Test SFT Model - Verify Text2Cypher Learning
Tests if the model fulfills plan.md Phase 1 requirements
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json
import re
from pathlib import Path
import os

# Suppress warnings
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'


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


def load_model(checkpoint_path, base_model_path):
    """Load the fine-tuned model with memory optimization"""
    print(f"Loading model from {checkpoint_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)
    
    # Load base model with 8-bit quantization to save memory
    print("Loading base model with 8-bit quantization...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        load_in_8bit=True,  # Use 8-bit quantization
        device_map="auto",
        trust_remote_code=True,
        max_memory={0: "70GB"}  # Limit memory usage
    )
    
    # Load LoRA weights
    print("Loading LoRA weights...")
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()
    
    print("✓ Model loaded successfully")
    return model, tokenizer


def generate_cypher(model, tokenizer, question, system_prompt):
    """Generate Cypher query for a question"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question}"}
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.1,
            do_sample=True,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response.strip()


def validate_cypher_syntax(cypher):
    """Basic Cypher syntax validation"""
    issues = []
    
    # Check for basic MATCH/RETURN structure
    if not re.search(r'\bMATCH\b', cypher, re.IGNORECASE):
        issues.append("Missing MATCH clause")
    
    if not re.search(r'\bRETURN\b', cypher, re.IGNORECASE):
        issues.append("Missing RETURN clause")
    
    # Check for relationship variable names (critical rule)
    # Find all relationship patterns like [:relationship_type]
    relationships = re.findall(r'\[([^\]]+)\]', cypher)
    for rel in relationships:
        if ':' in rel and not re.match(r'^\w+:', rel):
            issues.append(f"Relationship missing variable name: [{rel}]")
    
    # Check for basic syntax errors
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
    
    # Extract node types from query
    node_matches = re.findall(r':(\w+)', cypher)
    for node_type in node_matches:
        if node_type not in valid_nodes and node_type not in valid_rels:
            # Could be a relationship
            continue
    
    # Extract relationship types
    rel_matches = re.findall(r'\[[\w]*:(\w+)\]', cypher)
    for rel_type in rel_matches:
        if rel_type not in valid_rels:
            issues.append(f"Invalid relationship type: {rel_type}")
    
    return len(issues) == 0, issues


def run_tests(checkpoint_path, base_model_path):
    """Run all tests"""
    print("="*80)
    print("SFT Model Test Suite")
    print("="*80)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Base Model: {base_model_path}")
    print("="*80)
    
    # Load model
    model, tokenizer = load_model(checkpoint_path, base_model_path)
    
    # System prompt (from training data)
    system_prompt = """Generate Cypher statement to query a biomedical graph database.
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
    
    # Run tests
    results = []
    syntax_valid = 0
    schema_valid = 0
    
    print(f"\nTesting {len(TEST_QUESTIONS)} questions...\n")
    
    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"[{i}/{len(TEST_QUESTIONS)}] Testing: {question}")
        
        # Generate Cypher
        cypher = generate_cypher(model, tokenizer, question, system_prompt)
        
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
    
    # Save detailed results
    output_file = Path(checkpoint_path).parent / "test_results.json"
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
    
    # Show some example outputs
    print("\n" + "="*80)
    print("SAMPLE OUTPUTS")
    print("="*80)
    for i in [0, 3, 9, 12]:  # Show a few examples
        r = results[i]
        print(f"\nQ: {r['question']}")
        print(f"A: {r['cypher']}")
        status = "✅ Valid" if r['syntax_valid'] and r['schema_valid'] else "⚠️ Issues"
        print(f"   {status}")
    
    print("\n" + "="*80)
    
    return overall_score >= 75


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test SFT Model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/sft_simple_h100/checkpoint_epoch_5",
        help="Path to checkpoint"
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="models/qwen2.5-coder-14b",
        help="Path to base model"
    )
    
    args = parser.parse_args()
    
    success = run_tests(args.checkpoint, args.base_model)
    
    if success:
        print("\n🎉 Model successfully fulfills plan.md Phase 1 requirements!")
    else:
        print("\n⚠️  Model needs improvement before proceeding to Phase 2")
