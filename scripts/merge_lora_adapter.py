#!/usr/bin/env python3
"""
Merge LoRA adapter into base model for Cypher Generator.

This script merges the SFT-trained LoRA adapter with the base Qwen2.5-Coder-14B model
to create a full checkpoint that can be used directly for RL training.

Usage:
    python scripts/merge_lora_adapter.py

The merged model will be saved to: models/qwen2.5-coder-14b-sft-merged
"""

import os
import sys
import torch
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def merge_lora_adapter():
    """Merge LoRA adapter into base model."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    # Paths
    base_model_path = project_root / "models" / "qwen2.5-coder-14b"
    adapter_path = project_root / "outputs" / "sft_simple_h100" / "checkpoint_epoch_5"
    output_path = project_root / "models" / "qwen2.5-coder-14b-sft-merged"
    
    print(f"Base model: {base_model_path}")
    print(f"LoRA adapter: {adapter_path}")
    print(f"Output path: {output_path}")
    
    # Verify paths exist
    if not base_model_path.exists():
        raise FileNotFoundError(f"Base model not found: {base_model_path}")
    if not adapter_path.exists():
        raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")
    
    print("\n1. Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_model_path),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    print(f"   Base model loaded: {base_model.config.model_type}")
    
    print("\n2. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(base_model_path),
        trust_remote_code=True,
    )
    print(f"   Tokenizer vocab size: {len(tokenizer)}")
    
    print("\n3. Loading LoRA adapter...")
    model_with_adapter = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        torch_dtype=torch.bfloat16,
    )
    print("   LoRA adapter loaded successfully")
    
    # Print adapter config
    peft_config = model_with_adapter.peft_config.get('default', None)
    if peft_config:
        print(f"   LoRA rank: {peft_config.r}")
        print(f"   LoRA alpha: {peft_config.lora_alpha}")
        print(f"   Target modules: {peft_config.target_modules}")
    
    print("\n4. Merging adapter into base model...")
    merged_model = model_with_adapter.merge_and_unload()
    print("   Merge completed")
    
    print(f"\n5. Saving merged model to {output_path}...")
    output_path.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(output_path), safe_serialization=True)
    tokenizer.save_pretrained(str(output_path))
    print("   Merged model saved successfully")
    
    # Verify the saved model
    print("\n6. Verifying saved model...")
    test_model = AutoModelForCausalLM.from_pretrained(
        str(output_path),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    print(f"   Verification passed: {test_model.config.model_type}")
    
    print("\n" + "="*60)
    print("SUCCESS! Merged model saved to:")
    print(f"  {output_path}")
    print("="*60)
    
    return str(output_path)


if __name__ == "__main__":
    merge_lora_adapter()

