#!/usr/bin/env python3
"""
SFT Training Script for Text2Cypher Agent
Based on rllm AgentSFTTrainer
"""
import hydra
from omegaconf import DictConfig

from rllm.trainer.agent_sft_trainer import AgentSFTTrainer


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="sft_trainer", version_base=None)
def main(config: DictConfig):
    """Train Text2Cypher agent with SFT"""
    print("="*80)
    print("Text2Cypher SFT Training")
    print("="*80)
    print(f"Model: {config.model.partial_pretrain}")
    print(f"Train files: {config.data.train_files}")
    print(f"Val files: {config.data.val_files}")
    print(f"Epochs: {config.trainer.total_epochs}")
    print(f"Batch size: {config.data.train_batch_size}")
    print(f"LoRA rank: {config.model.lora_rank}")
    print("="*80)
    
    # Initialize trainer
    trainer = AgentSFTTrainer(config=config)
    
    # Start training
    trainer.train()
    
    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()

