#!/usr/bin/env python3
"""
Quick test script to verify SFT data generation pipeline is working

This script tests:
1. vLLM server connection
2. Cypher generation
3. Cypher validation
4. Database execution
5. End-to-end pipeline

Usage:
    python test_sft_pipeline.py
"""

import sys
import json
import requests
from pathlib import Path

# Add PankBaseAgent to path
sys.path.append(str(Path(__file__).parent / "PankBaseAgent"))
sys.path.append(str(Path(__file__).parent / "PankBaseAgent" / "text_to_cypher" / "src"))

from PankBaseAgent.text_to_cypher.src.cypher_validator import validate_cypher
from PankBaseAgent.text_to_cypher.src.schema_loader import get_minimal_schema_for_llm


def test_vllm_connection(url: str = "http://localhost:8001/v1"):
    """Test 1: vLLM server connection"""
    print("="*80)
    print("TEST 1: vLLM Server Connection")
    print("="*80)
    
    try:
        response = requests.get(f"{url}/models", timeout=5)
        if response.status_code == 200:
            models = response.json()
            print("✅ vLLM server is running")
            print(f"Available models: {models}")
            return True
        else:
            print(f"❌ vLLM server returned status {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to vLLM server: {e}")
        print(f"Make sure vLLM is running on {url}")
        return False


def test_cypher_generation(url: str = "http://localhost:8001/v1", model: str = "qwen-judge"):
    """Test 2: Cypher query generation"""
    print("\n" + "="*80)
    print("TEST 2: Cypher Query Generation")
    print("="*80)
    
    schema = get_minimal_schema_for_llm()
    test_question = "Find genes that are upregulated in Beta Cell"
    
    prompt = f"""You are a Cypher query generator for a biomedical knowledge graph.

CRITICAL RULES:
1. Every relationship MUST have a variable name: [r:type] not [:type]
2. Always return format: WITH collect(DISTINCT nodes...) AS nodes, collect(DISTINCT edges...) AS edges RETURN nodes, edges;
3. Use WHERE constraints to filter results
4. ONLY output the Cypher query, no explanations

Schema:
{schema}

Question: {test_question}

Cypher query:"""
    
    try:
        response = requests.post(
            f"{url}/chat/completions",
            headers={"Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1000,
                "temperature": 0.3,
                "stop": ["\n\n", "Question:"]
            },
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            cypher = result['choices'][0]['message']['content'].strip()
            cypher = cypher.strip('`').strip()
            if cypher.startswith('cypher\n'):
                cypher = cypher[7:].strip()
            
            print("✅ Successfully generated Cypher query")
            print(f"\nQuestion: {test_question}")
            print(f"\nGenerated Cypher:\n{cypher}")
            return cypher
        else:
            print(f"❌ Generation failed with status {response.status_code}")
            print(response.text)
            return None
            
    except Exception as e:
        print(f"❌ Generation error: {e}")
        return None


def test_cypher_validation(cypher: str):
    """Test 3: Cypher validation"""
    print("\n" + "="*80)
    print("TEST 3: Cypher Validation")
    print("="*80)
    
    if not cypher:
        print("❌ No Cypher query to validate (generation failed)")
        return False
    
    try:
        validation = validate_cypher(cypher)
        print(f"Validation score: {validation['score']}/100")
        
        if validation['errors']:
            print("\nErrors found:")
            for error in validation['errors']:
                print(f"  - {error}")
        
        if validation['warnings']:
            print("\nWarnings:")
            for warning in validation['warnings']:
                print(f"  - {warning}")
        
        if validation['score'] >= 80:
            print("✅ Query passed validation (score ≥ 80)")
            return True
        else:
            print(f"❌ Query failed validation (score {validation['score']} < 80)")
            return False
            
    except Exception as e:
        print(f"❌ Validation error: {e}")
        return False


def test_database_execution(cypher: str):
    """Test 4: Database execution"""
    print("\n" + "="*80)
    print("TEST 4: Database Execution")
    print("="*80)
    
    if not cypher:
        print("❌ No Cypher query to execute (generation/validation failed)")
        return False
    
    api_url = "https://nzi5e9mb0f.execute-api.us-east-1.amazonaws.com/development/pank2-neo4j-api-development"
    
    try:
        cleaned_cypher = ' '.join(cypher.split())
        
        response = requests.post(
            api_url,
            headers={'Content-Type': 'application/json'},
            json={'query': cleaned_cypher},
            timeout=60
        )
        
        if response.status_code != 200:
            print(f"❌ Database returned status {response.status_code}")
            return False
        
        if not response.text.strip():
            print("❌ Empty response from database")
            return False
        
        if response.text.strip().startswith("Error:"):
            print(f"❌ Database error: {response.text}")
            return False
        
        try:
            result = response.json()
            
            # Check if result has data
            has_data = True
            if isinstance(result, dict):
                results_value = result.get('results', '')
                if isinstance(results_value, str):
                    if results_value.strip().lower() == "no results":
                        has_data = False
                    elif not results_value.strip():
                        has_data = False
                    else:
                        normalized = ' '.join(results_value.split())
                        if 'nodes, edges' in normalized.lower() and ('[], []' in normalized or '[][]' in normalized.replace(' ', '')):
                            has_data = False
            
            print("✅ Query executed successfully")
            print(f"Has data: {has_data}")
            
            # Show sample of results
            if has_data and isinstance(result, dict):
                results_str = str(result.get('results', ''))[:500]
                print(f"\nSample results:\n{results_str}...")
            
            return has_data
            
        except json.JSONDecodeError:
            print(f"❌ Invalid JSON response: {response.text[:200]}")
            return False
            
    except requests.Timeout:
        print("❌ Database query timeout (>60s)")
        return False
    except Exception as e:
        print(f"❌ Execution error: {e}")
        return False


def test_end_to_end():
    """Test 5: End-to-end pipeline"""
    print("\n" + "="*80)
    print("TEST 5: End-to-End Pipeline")
    print("="*80)
    
    test_questions = [
        "Find gene INS",
        "What genes are associated with type 1 diabetes?",
        "Get upregulated genes in Beta Cell"
    ]
    
    from generate_sft_dataset import CypherGenerator, CypherExecutor, SFTDatasetGenerator
    
    try:
        generator = CypherGenerator()
        executor = CypherExecutor()
        pipeline = SFTDatasetGenerator(
            generator=generator,
            executor=executor,
            min_validation_score=80,
            require_data=True
        )
        
        print(f"Testing with {len(test_questions)} questions...\n")
        
        successful = 0
        for i, question in enumerate(test_questions, 1):
            print(f"\n[{i}/{len(test_questions)}] Question: {question}")
            
            example = pipeline.process_question(question)
            
            if example and example.error_message is None:
                print(f"  ✅ Success (score: {example.validation_score}, has_data: {example.has_data})")
                print(f"  Cypher: {example.cypher[:100]}...")
                successful += 1
            elif example:
                print(f"  ❌ Failed: {example.error_message}")
            else:
                print(f"  ❌ Failed: No example generated")
        
        print(f"\n{'='*80}")
        print(f"End-to-end test results: {successful}/{len(test_questions)} successful")
        print(f"{'='*80}")
        
        if successful >= 2:
            print("✅ Pipeline is working well!")
            return True
        elif successful >= 1:
            print("⚠️  Pipeline is partially working (some failures)")
            return True
        else:
            print("❌ Pipeline is not working (all queries failed)")
            return False
            
    except Exception as e:
        print(f"❌ Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "="*80)
    print("SFT DATA GENERATION PIPELINE TEST")
    print("="*80)
    print("\nThis script will test all components of the SFT data generation pipeline.")
    print("Make sure vLLM server is running on http://localhost:8001")
    print()
    
    # Test 1: vLLM connection
    vllm_ok = test_vllm_connection()
    if not vllm_ok:
        print("\n❌ Cannot proceed without vLLM server. Please start it first.")
        print("\nTo start vLLM server:")
        print("python -m vllm.entrypoints.openai.api_server \\")
        print("    --model Qwen/Qwen2.5-14B-Instruct \\")
        print("    --port 8001 \\")
        print("    --served-model-name qwen-judge \\")
        print("    --tensor-parallel-size 4 \\")
        print("    --gpu-memory-utilization 0.8")
        return
    
    # Test 2: Generation
    cypher = test_cypher_generation()
    
    # Test 3: Validation
    validation_ok = test_cypher_validation(cypher)
    
    # Test 4: Execution
    execution_ok = test_database_execution(cypher)
    
    # Test 5: End-to-end
    pipeline_ok = test_end_to_end()
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"1. vLLM Connection:     {'✅ PASS' if vllm_ok else '❌ FAIL'}")
    print(f"2. Cypher Generation:   {'✅ PASS' if cypher else '❌ FAIL'}")
    print(f"3. Cypher Validation:   {'✅ PASS' if validation_ok else '❌ FAIL'}")
    print(f"4. Database Execution:  {'✅ PASS' if execution_ok else '❌ FAIL'}")
    print(f"5. End-to-End Pipeline: {'✅ PASS' if pipeline_ok else '❌ FAIL'}")
    print("="*80)
    
    if all([vllm_ok, cypher, validation_ok, execution_ok, pipeline_ok]):
        print("\n🎉 All tests passed! You're ready to generate SFT data.")
        print("\nNext step:")
        print("python generate_sft_dataset.py --input synthetic_NL.json --output sft_dataset.jsonl --limit 100")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues before proceeding.")


if __name__ == "__main__":
    main()


