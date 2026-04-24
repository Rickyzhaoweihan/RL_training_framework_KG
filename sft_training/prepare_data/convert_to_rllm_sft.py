#!/usr/bin/env python3
"""
Convert SFT dataset to rLLM format

This script converts the generated SFT dataset (JSONL with question/cypher pairs)
into the format expected by rLLM's AgentSFTTrainer.

The rLLM SFT format expects:
- A Dataset object with 'problem' field
- Trajectories with state/action/observation structure

Usage:
    python convert_to_rllm_sft.py --input sft_dataset.jsonl --output sft_trajectories.jsonl
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass


@dataclass
class Text2CypherProblem:
    """Problem format for Text2Cypher task"""
    question: str
    schema_focus: str = ""
    
    def to_dict(self):
        return {
            'question': self.question,
            'schema_focus': self.schema_focus
        }


@dataclass
class Text2CypherTrajectory:
    """Trajectory format for rLLM SFT training"""
    problem: Dict
    cypher: str
    validation_score: int
    has_data: bool
    
    def to_rllm_format(self) -> Dict:
        """
        Convert to rLLM trajectory format
        
        rLLM expects trajectories with:
        - state: The current state/prompt
        - action: The agent's action (generated Cypher)
        - observation: The result/feedback
        - reward: Optional reward signal
        """
        return {
            'problem': self.problem,
            'trajectory': [
                {
                    'state': {
                        'question': self.problem['question'],
                        'schema_focus': self.problem.get('schema_focus', '')
                    },
                    'action': self.cypher,
                    'observation': {
                        'validation_score': self.validation_score,
                        'has_data': self.has_data,
                        'status': 'success'
                    },
                    'reward': 1.0 if self.has_data else 0.5
                }
            ]
        }


def convert_sft_to_rllm(input_path: Path, output_path: Path, 
                        min_score: int = 80, require_data: bool = True) -> None:
    """
    Convert SFT dataset to rLLM format
    
    Args:
        input_path: Path to input JSONL (from generate_sft_dataset.py)
        output_path: Path to output JSONL (for rLLM training)
        min_score: Minimum validation score to include
        require_data: Only include examples that returned data
    """
    trajectories = []
    
    with open(input_path) as f:
        for line in f:
            example = json.loads(line)
            
            # Filter based on criteria
            if example['validation_score'] < min_score:
                continue
            if require_data and not example['has_data']:
                continue
            if example.get('error_message'):
                continue
            
            # Create problem
            problem = Text2CypherProblem(
                question=example['question'],
                schema_focus=example.get('schema_focus', '')
            )
            
            # Create trajectory
            trajectory = Text2CypherTrajectory(
                problem=problem.to_dict(),
                cypher=example['cypher'],
                validation_score=example['validation_score'],
                has_data=example['has_data']
            )
            
            trajectories.append(trajectory.to_rllm_format())
    
    # Save trajectories
    with open(output_path, 'w') as f:
        for traj in trajectories:
            f.write(json.dumps(traj, ensure_ascii=False) + '\n')
    
    print(f"Converted {len(trajectories)} trajectories")
    print(f"Output saved to: {output_path}")


def create_simple_sft_format(input_path: Path, output_path: Path,
                             min_score: int = 80, require_data: bool = True) -> None:
    """
    Create simple question-answer format for standard SFT training
    
    This format is compatible with most SFT trainers including HuggingFace's SFTTrainer.
    Each example is a conversation with user question and assistant Cypher response.
    """
    conversations = []
    
    with open(input_path) as f:
        for line in f:
            example = json.loads(line)
            
            # Filter based on criteria
            if example['validation_score'] < min_score:
                continue
            if require_data and not example['has_data']:
                continue
            if example.get('error_message'):
                continue
            
            # Create conversation format
            conversation = {
                'messages': [
                    {
                        'role': 'user',
                        'content': example['question']
                    },
                    {
                        'role': 'assistant',
                        'content': example['cypher']
                    }
                ],
                'metadata': {
                    'validation_score': example['validation_score'],
                    'has_data': example['has_data'],
                    'schema_focus': example.get('schema_focus', '')
                }
            }
            
            conversations.append(conversation)
    
    # Save conversations
    with open(output_path, 'w') as f:
        for conv in conversations:
            f.write(json.dumps(conv, ensure_ascii=False) + '\n')
    
    print(f"Created {len(conversations)} conversation examples")
    print(f"Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert SFT dataset to rLLM format")
    parser.add_argument('--input', type=str, required=True,
                       help='Input JSONL file (from generate_sft_dataset.py)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output JSONL file (for rLLM training)')
    parser.add_argument('--format', type=str, choices=['rllm', 'simple'], default='simple',
                       help='Output format: rllm (trajectory) or simple (conversation)')
    parser.add_argument('--min-score', type=int, default=80,
                       help='Minimum validation score to include')
    parser.add_argument('--require-data', action='store_true', default=True,
                       help='Only include examples that returned data')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if args.format == 'rllm':
        convert_sft_to_rllm(
            input_path=input_path,
            output_path=output_path,
            min_score=args.min_score,
            require_data=args.require_data
        )
    else:
        create_simple_sft_format(
            input_path=input_path,
            output_path=output_path,
            min_score=args.min_score,
            require_data=args.require_data
        )


if __name__ == "__main__":
    main()


