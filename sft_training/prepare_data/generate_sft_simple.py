#!/usr/bin/env python3
"""
SFT Dataset Generation - Simplified Version Using PankBaseAgent

This version directly uses your existing PankBaseAgent.utils.pankbase_api_query
which already handles generation + validation + execution.

Usage:
    python generate_sft_simple.py --input synthetic_NL.json --output sft_dataset.jsonl --limit 10
"""

import json
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
import time
from dataclasses import dataclass, asdict
import re

# Add to path
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))


@dataclass
class SFTExample:
    """Single SFT training example"""
    question: str
    cypher: str
    has_data: bool
    execution_time_ms: float
    schema_focus: Optional[str] = None
    error_message: Optional[str] = None
    raw_response: Optional[str] = None


class SFTDatasetGenerator:
    """Generate SFT dataset using pankbase_api_query"""
    
    def __init__(self, require_data: bool = True):
        self.require_data = require_data
        
        # Import pankbase_api_query
        print("Importing PankBaseAgent utilities...")
        from PankBaseAgent.utils import pankbase_api_query
        self.pankbase_api_query = pankbase_api_query
        
        self.stats = {
            'total_questions': 0,
            'execution_failed': 0,
            'no_data_returned': 0,
            'successful': 0
        }
    
    def process_question(self, question: str, schema_focus: Optional[str] = None) -> Optional[SFTExample]:
        """Process a single question through pankbase_api_query"""
        self.stats['total_questions'] += 1
        
        start_time = time.time()
        
        try:
            # Use pankbase_api_query which does generation + validation + execution
            result_str = self.pankbase_api_query(question, 1)
            execution_time_ms = (time.time() - start_time) * 1000
            
            # Parse the result
            if "Status: success" in result_str:
                # Extract cypher query from the response
                cypher = self._extract_cypher(result_str)
                
                if not cypher:
                    self.stats['execution_failed'] += 1
                    return SFTExample(
                        question=question,
                        cypher="",
                        has_data=False,
                        execution_time_ms=execution_time_ms,
                        schema_focus=schema_focus,
                        error_message="Could not extract Cypher from response",
                        raw_response=result_str[:500]
                    )
                
                # Check if it has data
                has_data = self._check_has_data(result_str)
                
                if self.require_data and not has_data:
                    self.stats['no_data_returned'] += 1
                    return SFTExample(
                        question=question,
                        cypher=cypher,
                        has_data=False,
                        execution_time_ms=execution_time_ms,
                        schema_focus=schema_focus,
                        error_message="Query executed but returned no data",
                        raw_response=result_str[:500]
                    )
                
                # Success!
                self.stats['successful'] += 1
                return SFTExample(
                    question=question,
                    cypher=cypher,
                    has_data=has_data,
                    execution_time_ms=execution_time_ms,
                    schema_focus=schema_focus,
                    error_message=None,
                    raw_response=result_str[:500]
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
                    cypher="",
                    has_data=False,
                    execution_time_ms=execution_time_ms,
                    schema_focus=schema_focus,
                    error_message=f"Execution failed: {error_msg}",
                    raw_response=result_str[:500]
                )
                
        except Exception as e:
            self.stats['execution_failed'] += 1
            return SFTExample(
                question=question,
                cypher="",
                has_data=False,
                execution_time_ms=(time.time() - start_time) * 1000,
                schema_focus=schema_focus,
                error_message=f"Exception: {str(e)}"
            )
    
    def _extract_cypher(self, result_str: str) -> str:
        """Extract Cypher query from pankbase_api_query response"""
        # Look for cypher_query in the response
        match = re.search(r'"cypher_query":\s*"([^"]+)"', result_str)
        if match:
            cypher = match.group(1)
            # Unescape the cypher
            cypher = cypher.replace('\\"', '"').replace('\\n', '\n')
            return cypher
        
        # Alternative: look for cypher in JSON
        try:
            # Try to find JSON in the response
            json_match = re.search(r'\{.*"cypher_query".*\}', result_str, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                return data.get('cypher_query', '')
        except:
            pass
        
        return ""
    
    def _check_has_data(self, result_str: str) -> bool:
        """Check if API result contains actual data"""
        # Check for common empty result patterns
        if "No results" in result_str or "no results" in result_str.lower():
            return False
        if '"results": ""' in result_str or '"results":""' in result_str:
            return False
        if '[], []' in result_str or '[][]' in result_str.replace(' ', ''):
            return False
        
        # If we see actual data structures with content, assume it has data
        if '"results":' in result_str and len(result_str) > 300:
            # Check if there's actual content in results
            if '"id":' in result_str or '"name":' in result_str:
                return True
        
        return True  # Default to True if unclear
    
    def generate_dataset(self, 
                        questions: List[Dict],
                        output_path: Path,
                        batch_size: int = 50,
                        save_all: bool = False) -> None:
        """Generate SFT dataset from questions"""
        successful_examples = []
        all_examples = []
        
        print(f"Processing {len(questions)} questions...")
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
                
                # Update progress bar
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
        # Save successful examples
        with open(output_path, 'w') as f:
            for example in successful:
                f.write(json.dumps(asdict(example), ensure_ascii=False) + '\n')
        
        # Save all examples if requested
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
        print(f"  - Execution failed: {self.stats['execution_failed']}")
        print(f"  - No data returned: {self.stats['no_data_returned']}")
        print()
        print(f"Output saved to: {output_path}")
        print("="*80)


def main():
    parser = argparse.ArgumentParser(description="Generate SFT dataset using PankBaseAgent")
    parser.add_argument('--input', type=str, default='synthetic_NL.json',
                       help='Input JSON file with questions')
    parser.add_argument('--output', type=str, default='sft_dataset.jsonl',
                       help='Output JSONL file for SFT training')
    parser.add_argument('--batch-size', type=int, default=50,
                       help='Save progress every N questions')
    parser.add_argument('--require-data', action='store_true', default=True,
                       help='Only keep queries that return data')
    parser.add_argument('--save-all', action='store_true',
                       help='Save all examples including failures')
    parser.add_argument('--limit', type=int, default=None,
                       help='Limit number of questions (for testing)')
    
    args = parser.parse_args()
    
    # Load questions
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)
    
    with open(input_path) as f:
        questions = json.load(f)
    
    if args.limit:
        questions = questions[:args.limit]
        print(f"Limited to first {args.limit} questions for testing\n")
    
    # Generate dataset
    pipeline = SFTDatasetGenerator(require_data=args.require_data)
    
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


