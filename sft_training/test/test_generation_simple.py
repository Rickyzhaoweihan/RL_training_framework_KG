#!/usr/bin/env python3
"""
Simple test to see what Cypher is being generated and check database execution
"""

import sys
import os
from pathlib import Path

# Setup paths
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR / "PankBaseAgent"))
sys.path.insert(0, str(SCRIPT_DIR / "PankBaseAgent" / "text_to_cypher" / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

os.environ['NEO4J_SCHEMA_PATH'] = str(SCRIPT_DIR / 'PankBaseAgent' / 'text_to_cypher' / 'data' / 'input' / 'neo4j_schema.json')

print("="*80)
print("SIMPLE GENERATION TEST")
print("="*80)

# Test questions
test_questions = [
    "Find gene INS",
    "What genes are upregulated in Beta Cell?",
    "Get SNPs associated with gene MAFA"
]

print("\nInitializing Text2Cypher agent...")
try:
    import importlib.util
    
    # Load text2cypher_agent module
    agent_path = SCRIPT_DIR / "PankBaseAgent" / "text_to_cypher" / "src" / "text2cypher_agent.py"
    spec = importlib.util.spec_from_file_location("text2cypher_agent", agent_path)
    text2cypher_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(text2cypher_module)
    
    # Load cypher_validator module
    validator_path = SCRIPT_DIR / "PankBaseAgent" / "text_to_cypher" / "src" / "cypher_validator.py"
    spec = importlib.util.spec_from_file_location("cypher_validator", validator_path)
    validator_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator_module)
    
    agent = text2cypher_module.Text2CypherAgent(provider="local")
    validate_cypher = validator_module.validate_cypher
    print("✅ Agent initialized successfully")
except Exception as e:
    print(f"❌ Failed to initialize agent: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*80)
print("TESTING GENERATION")
print("="*80)

for i, question in enumerate(test_questions, 1):
    print(f"\n[{i}/{len(test_questions)}] Question: {question}")
    print("-"*80)
    
    # Generate Cypher
    try:
        cypher = agent.respond(question)
        print(f"✅ Generated Cypher:")
        print(cypher)
        print()
        
        # Validate
        validation = validate_cypher(cypher)
        print(f"Validation score: {validation['score']}/100")
        
        if validation['errors']:
            print("Errors:")
            for error in validation['errors']:
                print(f"  - {error}")
        
        if validation['warnings']:
            print("Warnings:")
            for warning in validation['warnings']:
                print(f"  - {warning}")
        
        # Try to execute
        print("\nTrying to execute on database...")
        from PankBaseAgent.utils import pankbase_api_query
        
        result = pankbase_api_query(question, 1)
        print("\nDatabase response:")
        print(result[:500] + "..." if len(result) > 500 else result)
        
        if "Status: success" in result:
            print("✅ Execution successful")
        else:
            print("❌ Execution failed")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print()

print("="*80)
print("TEST COMPLETE")
print("="*80)

