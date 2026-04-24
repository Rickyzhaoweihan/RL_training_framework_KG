#!/usr/bin/env python3
"""
Standalone SFT Training for Text2Cypher
No rllm dependencies - pure PyTorch + Transformers + FSDP
"""
import os
import sys
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    CPUOffload,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
import pandas as pd
from tqdm import tqdm
import argparse
from pathlib import Path

# Try to import bitsandbytes for 8-bit optimizer
try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False


class Text2CypherDataset(torch.utils.data.Dataset):
    """Simple dataset for multi-turn conversations"""
    
    def __init__(self, parquet_file, tokenizer, max_length=4096):
        self.df = pd.read_parquet(parquet_file)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        messages = self.df.iloc[idx]['messages']
        
        # Apply chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        
        # Tokenize
        encodings = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        input_ids = encodings['input_ids'].squeeze()
        attention_mask = encodings['attention_mask'].squeeze()
        
        # Create labels (mask non-assistant tokens)
        labels = input_ids.clone()
        
        # Simple approach: train on everything (can be improved)
        # For now, mask padding tokens
        labels[attention_mask == 0] = -100
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


def setup_distributed():
    """Initialize distributed training"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank = 0
        world_size = 1
        local_rank = 0
    
    if world_size > 1:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    
    return rank, world_size, local_rank


def cleanup_distributed():
    """Clean up distributed training"""
    if dist.is_initialized():
        dist.destroy_process_group()


def train(args):
    # Setup distributed
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f'cuda:{local_rank}')
    
    if rank == 0:
        print("="*80)
        print("Standalone Text2Cypher SFT Training")
        print("="*80)
        print(f"Model: {args.model_path}")
        print(f"Train data: {args.train_data}")
        print(f"World size: {world_size}")
        print(f"Epochs: {args.epochs}")
        print(f"Batch size: {args.batch_size}")
        print(f"Learning rate: {args.lr}")
        print(f"LoRA rank: {args.lora_rank}")
        print("="*80)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load datasets
    train_dataset = Text2CypherDataset(
        args.train_data,
        tokenizer,
        max_length=args.max_length
    )
    
    val_dataset = Text2CypherDataset(
        args.val_data,
        tokenizer,
        max_length=args.max_length
    ) if args.val_data else None
    
    # Create dataloaders
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    ) if world_size > 1 else None
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=4,
        pin_memory=True
    )
    
    if rank == 0:
        print(f"Train dataset size: {len(train_dataset)}")
        print(f"Steps per epoch: {len(train_loader)}")
    
    # Load model with bfloat16
    if rank == 0:
        print("Loading model...")
    
    # Try Flash Attention, fall back to SDPA if not available
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            trust_remote_code=True,
            device_map=None,
            low_cpu_mem_usage=True,
        )
        if rank == 0:
            print("✓ Using Flash Attention 2")
    except Exception as e:
        if rank == 0:
            print(f"⚠ Flash Attention 2 failed: {e}")
            print("⚠ Falling back to SDPA (scaled_dot_product_attention)")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
            device_map=None,
            low_cpu_mem_usage=True,
        )
    
    # Apply LoRA
    if args.lora_rank > 0:
        if rank == 0:
            print(f"Applying LoRA (rank={args.lora_rank})...")
        
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules="all-linear",
            lora_dropout=0.0,
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        
        if rank == 0:
            model.print_trainable_parameters()
    
    # Enable gradient checkpointing
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    # Convert all parameters to bfloat16 to ensure uniform dtype for FSDP
    # Do this BEFORE moving to GPU to save memory
    for param in model.parameters():
        if param.dtype == torch.float32:
            param.data = param.data.to(torch.bfloat16)
    
    # DON'T move to device yet - FSDP will handle device placement
    # This avoids loading the full model on each GPU before sharding
    
    # Wrap with FSDP
    if world_size > 1:
        if rank == 0:
            print("Wrapping with FSDP...")
        
        # Get the transformer layer class for wrapping
        transformer_layer_cls = None
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            if len(model.model.layers) > 0:
                transformer_layer_cls = type(model.model.layers[0])
        
        auto_wrap_policy = None
        if transformer_layer_cls is not None:
            auto_wrap_policy = transformer_auto_wrap_policy(
                model,
                transformer_layer_cls={transformer_layer_cls}
            )
        
        mixed_precision = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        )
        
        # Use CPU offloading to avoid the 27GB GPU allocation
        # This moves parameters to CPU when not in use
        model = FSDP(
            model,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mixed_precision,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=local_rank,
            limit_all_gathers=True,
            use_orig_params=True,  # Required for LoRA
            cpu_offload=CPUOffload(offload_params=True),  # OFFLOAD TO CPU!
            sync_module_states=True,  # Sync model states across ranks
        )
    
    # Optimizer - Use memory-efficient optimizer
    if args.use_sgd:
        if rank == 0:
            print("Using SGD optimizer (minimal memory, no optimizer state)")
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=0.01
        )
    elif HAS_BNB:
        if rank == 0:
            print("Using 8-bit AdamW optimizer (saves ~50% memory)")
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01
        )
    else:
        if rank == 0:
            print("Warning: bitsandbytes not available, using standard AdamW")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01
        )
    
    # Scheduler
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    if rank == 0:
        print(f"Total steps: {total_steps}")
        print(f"Warmup steps: {warmup_steps}")
        print("="*80)
        print("Starting training...")
        print("="*80)
    
    # Training loop
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        epoch_loss = 0.0
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{args.epochs}",
            disable=(rank != 0)
        )
        
        for step, batch in enumerate(progress_bar):
            # Memory profiling on first step
            if step == 0 and rank == 0:
                print("\n=== Memory before forward ===")
                print(f"Allocated: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")
                print(f"Reserved: {torch.cuda.memory_reserved(device) / 1024**3:.2f} GB")
            
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            if step == 0 and rank == 0:
                print("\n=== Memory after moving batch to device ===")
                print(f"Allocated: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            
            if step == 0 and rank == 0:
                print("\n=== Memory after forward ===")
                print(f"Allocated: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")
                print(f"Reserved: {torch.cuda.memory_reserved(device) / 1024**3:.2f} GB")
            
            # Backward pass
            try:
                loss.backward()
            except RuntimeError as e:
                if step == 0 and rank == 0:
                    print(f"\n=== OOM during backward! ===")
                    print(f"Error: {e}")
                    print(f"Allocated before OOM: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")
                raise
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            # Optimizer step
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
            # Logging
            epoch_loss += loss.item()
            global_step += 1
            
            if rank == 0:
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.2e}'
                })
        
        # Epoch summary
        avg_loss = epoch_loss / len(train_loader)
        if rank == 0:
            print(f"\nEpoch {epoch+1} - Average Loss: {avg_loss:.4f}\n")
        
        # Save checkpoint
        if rank == 0:
            save_dir = Path(args.output_dir) / f"checkpoint_epoch_{epoch+1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"Saving checkpoint to {save_dir}...")
            
            # Save LoRA adapters
            if args.lora_rank > 0:
                if world_size > 1:
                    # Unwrap FSDP
                    model.module.save_pretrained(save_dir)
                else:
                    model.save_pretrained(save_dir)
            else:
                # Save full model
                if world_size > 1:
                    # TODO: Implement full model saving with FSDP
                    print("Full model saving with FSDP not implemented yet")
                else:
                    model.save_pretrained(save_dir)
            
            tokenizer.save_pretrained(save_dir)
            print(f"Checkpoint saved!\n")
    
    if rank == 0:
        print("="*80)
        print("Training complete!")
        print(f"Final model saved to: {args.output_dir}")
        print("="*80)
    
    cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description="Standalone SFT Training")
    parser.add_argument("--model_path", type=str, required=True, help="Path to base model")
    parser.add_argument("--train_data", type=str, required=True, help="Path to training parquet")
    parser.add_argument("--val_data", type=str, default=None, help="Path to validation parquet")
    parser.add_argument("--output_dir", type=str, default="outputs/sft_standalone", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per GPU")
    parser.add_argument("--max_length", type=int, default=3072, help="Max sequence length")
    parser.add_argument("--lr", type=float, default=5e-6, help="Learning rate")
    parser.add_argument("--lora_rank", type=int, default=32, help="LoRA rank (0 to disable)")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--gradient_checkpointing", action="store_true", help="Enable gradient checkpointing")
    parser.add_argument("--use_sgd", action="store_true", help="Use SGD instead of AdamW (much less memory)")
    
    args = parser.parse_args()
    
    train(args)


if __name__ == "__main__":
    main()

