#!/usr/bin/env python3
"""
Ultra-Simple SFT Training - No FSDP, just DDP
Single GPU or simple multi-GPU with model replication
"""
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
import pandas as pd
from tqdm import tqdm
import argparse


class Text2CypherDataset(torch.utils.data.Dataset):
    def __init__(self, parquet_file, tokenizer, max_length=512):
        self.df = pd.read_parquet(parquet_file)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        messages = self.df.iloc[idx]['messages']
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        encodings = self.tokenizer(text, truncation=True, max_length=self.max_length, 
                                   padding='max_length', return_tensors='pt')
        
        input_ids = encodings['input_ids'].squeeze()
        attention_mask = encodings['attention_mask'].squeeze()
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}


def train(args):
    # Setup
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    
    if world_size > 1:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    
    device = torch.device(f'cuda:{local_rank}')
    
    if rank == 0:
        print("="*80)
        print("Simple SFT Training (DDP, no FSDP)")
        print("="*80)
        print(f"Model: {args.model_path}")
        print(f"GPUs: {world_size}")
        print(f"Batch size per GPU: {args.batch_size}")
        print(f"Max length: {args.max_length}")
        print("="*80)
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Dataset
    train_dataset = Text2CypherDataset(args.train_data, tokenizer, args.max_length)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank) if world_size > 1 else None
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, 
                             shuffle=(train_sampler is None), num_workers=4, pin_memory=True)
    
    if rank == 0:
        print(f"Dataset size: {len(train_dataset)}")
        print(f"Steps per epoch: {len(train_loader)}")
    
    # Load model
    if rank == 0:
        print("Loading model...")
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    
    # Apply LoRA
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
    
    # Move to GPU
    model = model.to(device)
    
    # Wrap with DDP if multi-GPU
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    
    # Optimizer - Use AdamW for better convergence
    if rank == 0:
        print("Using AdamW optimizer")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01
    )
    
    # Scheduler
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    
    if rank == 0:
        print("="*80)
        print("Starting training...")
        print("="*80)
    
    # Training loop with detailed logging
    best_loss = float('inf')
    training_history = []
    
    for epoch in range(args.epochs):
        model.train()
        if train_sampler:
            train_sampler.set_epoch(epoch)
        
        epoch_loss = 0.0
        num_batches = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", disable=(rank != 0))
        
        for step, batch in enumerate(progress_bar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
            # Track metrics
            epoch_loss += loss.item()
            num_batches += 1
            
            if rank == 0:
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{epoch_loss/num_batches:.4f}'
                })
                
                # Print every 50 steps
                if (step + 1) % 50 == 0:
                    print(f"\n[Epoch {epoch+1}/{args.epochs}] Step {step+1}/{len(train_loader)} - "
                          f"Loss: {loss.item():.4f}, Avg Loss: {epoch_loss/num_batches:.4f}")
        
        # Epoch summary
        avg_epoch_loss = epoch_loss / num_batches
        training_history.append({
            'epoch': epoch + 1,
            'avg_loss': avg_epoch_loss,
            'num_batches': num_batches
        })
        
        if rank == 0:
            print(f"\n{'='*80}")
            print(f"EPOCH {epoch+1}/{args.epochs} SUMMARY")
            print(f"{'='*80}")
            print(f"Average Loss: {avg_epoch_loss:.4f}")
            print(f"Total Batches: {num_batches}")
            print(f"Learning Rate: {scheduler.get_last_lr()[0]:.2e}")
            
            # Check if best model
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                print(f"✓ New best loss! (Previous: {best_loss:.4f})")
            
            print(f"{'='*80}\n")
        
        # Save checkpoint
        if rank == 0:
            save_dir = f"{args.output_dir}/checkpoint_epoch_{epoch+1}"
            os.makedirs(save_dir, exist_ok=True)
            if world_size > 1:
                model.module.save_pretrained(save_dir)
            else:
                model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"✓ Checkpoint saved to {save_dir}\n")
    
    if world_size > 1:
        dist.destroy_process_group()
    
    # Final summary
    if rank == 0:
        print("\n" + "="*80)
        print("TRAINING COMPLETE!")
        print("="*80)
        print(f"\nTraining History:")
        print(f"{'Epoch':<10} {'Avg Loss':<15} {'Batches':<10}")
        print("-" * 40)
        for record in training_history:
            print(f"{record['epoch']:<10} {record['avg_loss']:<15.4f} {record['num_batches']:<10}")
        
        print(f"\n{'='*80}")
        print(f"Best Loss Achieved: {best_loss:.4f}")
        print(f"Final Model Location: {args.output_dir}/checkpoint_epoch_{args.epochs}")
        print(f"{'='*80}")
        
        # Save training history
        import json
        history_file = f"{args.output_dir}/training_history.json"
        with open(history_file, 'w') as f:
            json.dump({
                'training_history': training_history,
                'best_loss': best_loss,
                'config': vars(args)
            }, f, indent=2)
        print(f"\n✓ Training history saved to: {history_file}")
        print("="*80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/sft_simple")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=4)
    
    args = parser.parse_args()
    train(args)

