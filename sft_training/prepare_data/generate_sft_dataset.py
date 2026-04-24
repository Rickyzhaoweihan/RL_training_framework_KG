#!/usr/bin/env python3
"""
SFT Dataset Generation Pipeline for Text2Cypher

This script generates high-quality SFT training data by:
1. Loading questions from synthetic_NL.json
2. Using Qwen2.5-14B-Instruct (via vLLM) to generate Cypher queries
3. Validating queries using cypher_validator
4. Executing queries against live Neo4j database
5. Filtering for successful queries that return data
6. Saving validated question-cypher pairs in SFT format

Usage:
    python generate_sft_dataset.py --input synthetic_NL.json --output sft_dataset.jsonl --batch-size 50

Output format (JSONL):
    {"question": "...", "cypher": "...", "validation_score": 95, "has_data": true}
"""

import json
import requests
import argparse
import sys
import os
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
import time
from dataclasses import dataclass, asdict

# Add PankBaseAgent to path for imports
sys.path.append(str(Path(__file__).parent / "PankBaseAgent"))
sys.path.append(str(Path(__file__).parent / "PankBaseAgent" / "text_to_cypher" / "src"))

from PankBaseAgent.text_to_cypher.src.cypher_validator import validate_cypher
from PankBaseAgent.text_to_cypher.src.schema_loader import get_minimal_schema_for_llm


@dataclass
class SFTExample:
    """Single SFT training example"""
    question: str
    cypher: str
    validation_score: int
    has_data: bool
    execution_time_ms: float
    schema_focus: Optional[str] = None
    error_message: Optional[str] = None


class CypherGenerator:
    """Generate Cypher queries using vLLM-hosted Qwen2.5-14B-Instruct"""
    
    SYSTEM_RULES = """You are a Cypher query generator for a biomedical knowledge graph.

CRITICAL RULES:
1. Every relationship MUST have a variable name: [r:type] not [:type]
2. Always return format: WITH collect(DISTINCT nodes...) AS nodes, collect(DISTINCT edges...) AS edges RETURN nodes, edges;
3. Use WHERE constraints to filter results (avoid returning ALL nodes)
4. Disease name: use 'type 1 diabetes' (lowercase)
5. Name ALL variables in MATCH clause
6. Use DISTINCT in all collect()
7. ONLY output the Cypher query, no explanations or markdown

Schema:
{schema}

GOOD EXAMPLES:
Query: 'Find gene with name INS'
MATCH (g:gene) WHERE g.name = 'INS'
WITH collect(DISTINCT g) AS nodes, [] AS edges
RETURN nodes, edges;

Query: 'Get SNPs that have QTL_for relationships with gene MAFA'
MATCH (sn:snp)-[r:QTL_for]->(g:gene) WHERE g.name = 'MAFA'
WITH collect(DISTINCT sn)+collect(DISTINCT g) AS nodes, collect(DISTINCT r) AS edges
RETURN nodes, edges;

Query: 'Get upregulated genes in Alpha Cell'
MATCH (g:gene)-[deg:DEG_in]->(ct:cell_type) WHERE ct.name = 'Alpha Cell' AND deg.UpOrDownRegulation = 'up'
WITH collect(DISTINCT g)+collect(DISTINCT ct) AS nodes, collect(DISTINCT deg) AS edges
RETURN nodes, edges;

BAD EXAMPLES (DO NOT DO THIS):
WRONG: MATCH (sn:snp)-[r:QTL_for]->(g:gene) (no WHERE - returns ALL SNPs!)
WRONG: MATCH (g:gene)-[:function_annotation]->(fo:gene_ontology) (missing variable name)
WRONG: MATCH (g:gene) (no WHERE - returns ALL genes!)
"""
    
    def __init__(self, vllm_url: str = "http://localhost:8001/v1", model_name: str = "qwen-judge"):
        self.vllm_url = vllm_url
        self.model_name = model_name
        self.schema = get_minimal_schema_for_llm()
        self.system_prompt = self.SYSTEM_RULES.format(schema=self.schema)
        
    def generate(self, question: str, temperature: float = 0.3, max_retries: int = 3) -> Optional[str]:
        """Generate Cypher query for a given question"""
        prompt = f"{self.system_prompt}\n\nQuestion: {question}\n\nCypher query:"
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.vllm_url}/chat/completions",
                    headers={"Content-Type": "application/json"},
                    json={
                        "model": self.model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 1000,
                        "temperature": temperature,
                        "stop": ["\n\n", "Question:", "WRONG:", "BAD:"]
                    },
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    cypher = result['choices'][0]['message']['content'].strip()
                    # Clean up common formatting issues
                    cypher = cypher.strip('`').strip()
                    if cypher.startswith('cypher\n'):
                        cypher = cypher[7:].strip()
                    return cypher
                else:
                    print(f"API error (attempt {attempt+1}/{max_retries}): {response.status_code}")
                    time.sleep(1)
                    
            except Exception as e:
                print(f"Generation error (attempt {attempt+1}/{max_retries}): {e}")
                time.sleep(1)
        
        return None


class CypherExecutor:
    """Execute Cypher queries against Pankbase API"""
    
    def __init__(self, api_url: str = "https://nzi5e9mb0f.execute-api.us-east-1.amazonaws.com/development/pank2-neo4j-api-development"):
        self.api_url = api_url
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
    
    def execute(self, cypher: str, timeout: int = 60) -> Dict:
        """
        Execute Cypher query and return results
        
        Returns:
            {
                'success': bool,
                'has_data': bool,
                'result': dict or None,
                'error': str or None,
                'execution_time_ms': float
            }
        """
        start_time = time.time()
        
        try:
            # Clean cypher for JSON submission
            cleaned_cypher = ' '.join(cypher.split())
            
            response = self.session.post(
                self.api_url,
                json={'query': cleaned_cypher},
                timeout=timeout
            )
            
            execution_time_ms = (time.time() - start_time) * 1000
            
            if response.status_code != 200:
                return {
                    'success': False,
                    'has_data': False,
                    'result': None,
                    'error': f"HTTP {response.status_code}",
                    'execution_time_ms': execution_time_ms
                }
            
            if not response.text.strip():
                return {
                    'success': False,
                    'has_data': False,
                    'result': None,
                    'error': "Empty response",
                    'execution_time_ms': execution_time_ms
                }
            
            if response.text.strip().startswith("Error:"):
                return {
                    'success': False,
                    'has_data': False,
                    'result': None,
                    'error': response.text,
                    'execution_time_ms': execution_time_ms
                }
            
            try:
                result = response.json()
                
                # Check if result has actual data
                has_data = True
                if isinstance(result, dict):
                    results_value = result.get('results', '')
                    if isinstance(results_value, str):
                        if results_value.strip().lower() == "no results":
                            has_data = False
                        elif not results_value.strip():
                            has_data = False
                        else:
                            # Check for empty nodes and edges
                            normalized = ' '.join(results_value.split())
                            if 'nodes, edges' in normalized.lower() and ('[], []' in normalized or '[][]' in normalized.replace(' ', '')):
                                has_data = False
                
                return {
                    'success': True,
                    'has_data': has_data,
                    'result': result,
                    'error': None,
                    'execution_time_ms': execution_time_ms
                }
                
            except json.JSONDecodeError:
                return {
                    'success': False,
                    'has_data': False,
                    'result': None,
                    'error': f"Invalid JSON: {response.text[:200]}",
                    'execution_time_ms': execution_time_ms
                }
                
        except requests.Timeout:
            return {
                'success': False,
                'has_data': False,
                'result': None,
                'error': "Timeout",
                'execution_time_ms': timeout * 1000
            }
        except Exception as e:
            return {
                'success': False,
                'has_data': False,
                'result': None,
                'error': str(e),
                'execution_time_ms': (time.time() - start_time) * 1000
            }


class SFTDatasetGenerator:
    """Main pipeline for generating SFT dataset"""
    
    def __init__(self, 
                 generator: CypherGenerator,
                 executor: CypherExecutor,
                 min_validation_score: int = 80,
                 require_data: bool = True):
        self.generator = generator
        self.executor = executor
        self.min_validation_score = min_validation_score
        self.require_data = require_data
        
        self.stats = {
            'total_questions': 0,
            'generation_failed': 0,
            'validation_failed': 0,
            'execution_failed': 0,
            'no_data_returned': 0,
            'successful': 0
        }
    
    def process_question(self, question: str, schema_focus: Optional[str] = None) -> Optional[SFTExample]:
        """Process a single question through the pipeline"""
        self.stats['total_questions'] += 1
        
        # Step 1: Generate Cypher
        cypher = self.generator.generate(question)
        if not cypher:
            self.stats['generation_failed'] += 1
            return None
        
        # Step 2: Validate Cypher
        validation = validate_cypher(cypher)
        if validation['score'] < self.min_validation_score:
            self.stats['validation_failed'] += 1
            return SFTExample(
                question=question,
                cypher=cypher,
                validation_score=validation['score'],
                has_data=False,
                execution_time_ms=0,
                schema_focus=schema_focus,
                error_message=f"Validation score too low: {validation['score']}"
            )
        
        # Step 3: Execute against database
        exec_result = self.executor.execute(cypher)
        
        if not exec_result['success']:
            self.stats['execution_failed'] += 1
            return SFTExample(
                question=question,
                cypher=cypher,
                validation_score=validation['score'],
                has_data=False,
                execution_time_ms=exec_result['execution_time_ms'],
                schema_focus=schema_focus,
                error_message=exec_result['error']
            )
        
        if self.require_data and not exec_result['has_data']:
            self.stats['no_data_returned'] += 1
            return SFTExample(
                question=question,
                cypher=cypher,
                validation_score=validation['score'],
                has_data=False,
                execution_time_ms=exec_result['execution_time_ms'],
                schema_focus=schema_focus,
                error_message="Query executed but returned no data"
            )
        
        # Success!
        self.stats['successful'] += 1
        return SFTExample(
            question=question,
            cypher=cypher,
            validation_score=validation['score'],
            has_data=exec_result['has_data'],
            execution_time_ms=exec_result['execution_time_ms'],
            schema_focus=schema_focus,
            error_message=None
        )
    
    def generate_dataset(self, 
                        questions: List[Dict],
                        output_path: Path,
                        batch_size: int = 50,
                        save_all: bool = False) -> None:
        """
        Generate SFT dataset from questions
        
        Args:
            questions: List of question dicts with 'question' and optional 'schema_focus'
            output_path: Path to save JSONL output
            batch_size: Save progress every N questions
            save_all: If True, save all examples including failures (for analysis)
        """
        successful_examples = []
        all_examples = []
        
        print(f"Processing {len(questions)} questions...")
        print(f"Min validation score: {self.min_validation_score}")
        print(f"Require data: {self.require_data}")
        print(f"Save all examples: {save_all}")
        print()
        
        with tqdm(total=len(questions), desc="Generating SFT data") as pbar:
            for i, q_dict in enumerate(questions):
                question = q_dict.get('question', '')
                schema_focus = q_dict.get('schema_focus')
                
                if not question.strip():
                    continue
                
                example = self.process_question(question, schema_focus)
                
                if example:
                    all_examples.append(example)
                    
                    if example.error_message is None:
                        successful_examples.append(example)
                
                # Update progress bar with stats
                pbar.set_postfix({
                    'success': self.stats['successful'],
                    'failed': self.stats['total_questions'] - self.stats['successful']
                })
                pbar.update(1)
                
                # Save progress periodically
                if (i + 1) % batch_size == 0:
                    self._save_progress(output_path, successful_examples, all_examples, save_all)
        
        # Final save
        self._save_progress(output_path, successful_examples, all_examples, save_all)
        
        # Print final statistics
        self._print_stats(output_path)
    
    def _save_progress(self, output_path: Path, successful: List[SFTExample], 
                      all_examples: List[SFTExample], save_all: bool) -> None:
        """Save current progress to disk"""
        # Save successful examples (for SFT training)
        with open(output_path, 'w') as f:
            for example in successful:
                f.write(json.dumps(asdict(example), ensure_ascii=False) + '\n')
        
        # Save all examples (for analysis) if requested
        if save_all and all_examples:
            all_path = output_path.parent / f"{output_path.stem}_all{output_path.suffix}"
            with open(all_path, 'w') as f:
                for example in all_examples:
                    f.write(json.dumps(asdict(example), ensure_ascii=False) + '\n')
    
    def _print_stats(self, output_path: Path) -> None:
        """Print final statistics"""
        print("\n" + "="*80)
        print("SFT Dataset Generation Complete")
        print("="*80)
        print(f"Total questions processed: {self.stats['total_questions']}")
        print(f"Successful examples: {self.stats['successful']} ({self.stats['successful']/max(1, self.stats['total_questions'])*100:.1f}%)")
        print()
        print("Failures breakdown:")
        print(f"  - Generation failed: {self.stats['generation_failed']}")
        print(f"  - Validation failed: {self.stats['validation_failed']}")
        print(f"  - Execution failed: {self.stats['execution_failed']}")
        print(f"  - No data returned: {self.stats['no_data_returned']}")
        print()
        print(f"Output saved to: {output_path}")
        print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Generate SFT dataset for Text2Cypher")
    parser.add_argument('--input', type=str, default='synthetic_NL.json',
                       help='Input JSON file with questions')
    parser.add_argument('--output', type=str, default='sft_dataset.jsonl',
                       help='Output JSONL file for SFT training')
    parser.add_argument('--batch-size', type=int, default=50,
                       help='Save progress every N questions')
    parser.add_argument('--min-score', type=int, default=80,
                       help='Minimum validation score (0-100)')
    parser.add_argument('--require-data', action='store_true', default=True,
                       help='Only keep queries that return data')
    parser.add_argument('--save-all', action='store_true',
                       help='Save all examples including failures (for analysis)')
    parser.add_argument('--vllm-url', type=str, default='http://localhost:8001/v1',
                       help='vLLM server URL')
    parser.add_argument('--model-name', type=str, default='qwen-judge',
                       help='Model name in vLLM')
    parser.add_argument('--limit', type=int, default=None,
                       help='Limit number of questions to process (for testing)')
    
    args = parser.parse_args()
    
    # Load input questions
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    with open(input_path) as f:
        questions = json.load(f)
    
    if args.limit:
        questions = questions[:args.limit]
        print(f"Limited to first {args.limit} questions for testing")
    
    # Initialize components
    generator = CypherGenerator(vllm_url=args.vllm_url, model_name=args.model_name)
    executor = CypherExecutor()
    
    pipeline = SFTDatasetGenerator(
        generator=generator,
        executor=executor,
        min_validation_score=args.min_score,
        require_data=args.require_data
    )
    
    # Generate dataset
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    pipeline.generate_dataset(
        questions=questions,
        output_path=output_path,
        batch_size=args.batch_size,
        save_all=args.save_all
    )


if __name__ == "__main__":
    main()

