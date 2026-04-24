#!/usr/bin/env python3
"""
SFT Dataset Generation Pipeline v2 - Using Existing PankBaseAgent

This version directly uses your existing PankBaseAgent infrastructure:
- Uses Text2CypherAgent for generation (with Qwen model via vLLM)
- Uses cypher_validator for validation
- Uses pankbase_api_query for execution

Usage:
    python generate_sft_dataset_v2.py --input synthetic_NL.json --output sft_dataset.jsonl --batch-size 50
"""

import json
import argparse
import sys
import os
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
import time
from dataclasses import dataclass, asdict

# Add PankBaseAgent to path
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR / "PankBaseAgent"))
sys.path.insert(0, str(SCRIPT_DIR / "PankBaseAgent" / "text_to_cypher" / "src"))

# Set environment for schema path
os.environ['NEO4J_SCHEMA_PATH'] = str(SCRIPT_DIR / 'PankBaseAgent' / 'text_to_cypher' / 'data' / 'input' / 'neo4j_schema.json')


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
    api_response: Optional[str] = None


class SFTDatasetGenerator:
    """Generate SFT dataset using existing PankBaseAgent infrastructure"""
    
    def __init__(self, 
                 min_validation_score: int = 80,
                 require_data: bool = True,
                 use_refinement: bool = False):
        self.min_validation_score = min_validation_score
        self.require_data = require_data
        self.use_refinement = use_refinement
        
        # Initialize Text2Cypher agent (will use vLLM)
        print("Initializing Text2Cypher agent...")
        
        # Import from the correct module path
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
        
        self.agent = text2cypher_module.Text2CypherAgent(provider="local")  # Uses vLLM at localhost:8000
        self.validate_cypher = validator_module.validate_cypher
        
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
        
        start_time = time.time()
        
        # Step 1: Generate Cypher using Text2CypherAgent
        try:
            if self.use_refinement:
                # Use refinement for better quality
                result = self.agent.respond_with_refinement(question)
                cypher = result['cypher']
                validation = result['validation_report']
            else:
                # Simple generation
                cypher = self.agent.respond(question)
                validation = self.validate_cypher(cypher)
        except Exception as e:
            self.stats['generation_failed'] += 1
            return SFTExample(
                question=question,
                cypher="",
                validation_score=0,
                has_data=False,
                execution_time_ms=0,
                schema_focus=schema_focus,
                error_message=f"Generation failed: {str(e)}"
            )
        
        # Step 2: Check validation score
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
        
        # Step 3: Execute using pankbase_api_query
        # Import here to avoid circular imports
        sys.path.insert(0, str(SCRIPT_DIR))
        from PankBaseAgent.utils import pankbase_api_query
        
        try:
            # Use the existing pankbase_api_query function
            result_str = pankbase_api_query(question, 1)
            
            execution_time_ms = (time.time() - start_time) * 1000
            
            # Parse the result
            if "Status: success" in result_str:
                # Extract the result
                has_data = self._check_has_data(result_str)
                
                if self.require_data and not has_data:
                    self.stats['no_data_returned'] += 1
                    return SFTExample(
                        question=question,
                        cypher=cypher,
                        validation_score=validation['score'],
                        has_data=False,
                        execution_time_ms=execution_time_ms,
                        schema_focus=schema_focus,
                        error_message="Query executed but returned no data",
                        api_response=result_str[:500]
                    )
                
                # Success!
                self.stats['successful'] += 1
                return SFTExample(
                    question=question,
                    cypher=cypher,
                    validation_score=validation['score'],
                    has_data=has_data,
                    execution_time_ms=execution_time_ms,
                    schema_focus=schema_focus,
                    error_message=None,
                    api_response=result_str[:500]
                )
            else:
                # Execution failed
                self.stats['execution_failed'] += 1
                error_msg = "Unknown error"
                if "Status: error" in result_str:
                    error_msg = result_str.split("Error:")[1].split("\n")[0] if "Error:" in result_str else "Execution error"
                elif "Status: timeout" in result_str:
                    error_msg = "Timeout"
                
                return SFTExample(
                    question=question,
                    cypher=cypher,
                    validation_score=validation['score'],
                    has_data=False,
                    execution_time_ms=execution_time_ms,
                    schema_focus=schema_focus,
                    error_message=f"Execution failed: {error_msg}",
                    api_response=result_str[:500]
                )
                
        except Exception as e:
            self.stats['execution_failed'] += 1
            return SFTExample(
                question=question,
                cypher=cypher,
                validation_score=validation['score'],
                has_data=False,
                execution_time_ms=(time.time() - start_time) * 1000,
                schema_focus=schema_focus,
                error_message=f"Execution exception: {str(e)}"
            )
    
    def _check_has_data(self, result_str: str) -> bool:
        """Check if API result contains actual data"""
        # Check for common empty result patterns
        if "No results" in result_str:
            return False
        if '"results": ""' in result_str:
            return False
        if '[], []' in result_str or '[][]' in result_str.replace(' ', ''):
            return False
        
        # If we see actual data structures, assume it has data
        if '"results":' in result_str and len(result_str) > 200:
            return True
        
        return True  # Default to True if unclear
    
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
        print(f"Use refinement: {self.use_refinement}")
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
    parser = argparse.ArgumentParser(description="Generate SFT dataset for Text2Cypher (v2 - using PankBaseAgent)")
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
    parser.add_argument('--use-refinement', action='store_true',
                       help='Use iterative refinement for better quality (slower)')
    parser.add_argument('--save-all', action='store_true',
                       help='Save all examples including failures (for analysis)')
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
    
    # Initialize pipeline
    pipeline = SFTDatasetGenerator(
        min_validation_score=args.min_score,
        require_data=args.require_data,
        use_refinement=args.use_refinement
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

