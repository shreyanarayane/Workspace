#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Complete FiNQA Training Script for Qubrid Platform
Implements all required tasks with enhanced checkpointing:
- Task 2.1: LoRA fine-tuning
- Task 2.2: Weighted loss (70% CoT, 30% answer)
- Task 2.3: Hyperparameter tuning
- Task 2.4: Full training with validation monitoring (3-5 epochs)

Enhanced Features:
- Checkpoints saved every N steps
- Resume from last checkpoint
- Emergency checkpoint on interruption
- Multiple checkpoint retention
"""

from tqdm import tqdm
import json
import os
from datetime import datetime
import time
import logging
from utils import *
from config import parameters as conf, setup_qubrid_environment
from torch import nn
import torch
import torch.optim as optim
from itertools import product
import glob
import shutil
import psutil
import gc

from Model import Bert_model, print_model_info

# Load tokenizer and model config
if conf.pretrained_model == "bert":
    from transformers import BertTokenizer, BertConfig
    tokenizer = BertTokenizer.from_pretrained(conf.model_size)
    model_config = BertConfig.from_pretrained(conf.model_size)
elif conf.pretrained_model == "roberta":
    from transformers import RobertaTokenizer, RobertaConfig
    tokenizer = RobertaTokenizer.from_pretrained(conf.model_size)
    model_config = RobertaConfig.from_pretrained(conf.model_size)

# Import PEFT for LoRA
try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("⚠️  WARNING: peft library not installed. LoRA will not be available.")
    print("Install with: pip install peft")


# ============================================================
# CONFIG VALIDATION AND DEFAULTS
# ============================================================
def validate_and_set_defaults(conf):
    """Ensure all required config parameters exist with sensible defaults"""
    
    # Checkpoint settings
    if not hasattr(conf, 'checkpoint_every_n_steps'):
        conf.checkpoint_every_n_steps = 500
    if not hasattr(conf, 'save_checkpoints'):
        conf.save_checkpoints = True
    if not hasattr(conf, 'keep_last_n_checkpoints'):
        conf.keep_last_n_checkpoints = 3
    
    # Batch sizes
    if not hasattr(conf, 'batch_size_test'):
        conf.batch_size_test = conf.batch_size if hasattr(conf, 'batch_size') else 32
    
    # Logging
    if not hasattr(conf, 'report_loss'):
        conf.report_loss = 100
    
    # LoRA settings
    if not hasattr(conf, 'use_lora'):
        conf.use_lora = False
    if not hasattr(conf, 'lora_r'):
        conf.lora_r = 8
    if not hasattr(conf, 'lora_alpha'):
        conf.lora_alpha = 16
    if not hasattr(conf, 'lora_dropout'):
        conf.lora_dropout = 0.1
    if not hasattr(conf, 'lora_target_modules'):
        conf.lora_target_modules = ["query", "value"]
    
    # Weighted loss settings
    if not hasattr(conf, 'cot_weight'):
        conf.cot_weight = 0.7
    if not hasattr(conf, 'answer_weight'):
        conf.answer_weight = 0.3
    
    # Hyperparameter tuning settings
    if not hasattr(conf, 'enable_hyperparam_tuning'):
        conf.enable_hyperparam_tuning = False
    if not hasattr(conf, 'learning_rate_search'):
        conf.learning_rate_search = [1e-5, 5e-5, 1e-4]
    if not hasattr(conf, 'batch_size_search'):
        conf.batch_size_search = [16, 32]
    if not hasattr(conf, 'tuning_steps'):
        conf.tuning_steps = 100
    
    # Early stopping settings
    if not hasattr(conf, 'enable_early_stopping'):
        conf.enable_early_stopping = True
    if not hasattr(conf, 'early_stopping_patience'):
        conf.early_stopping_patience = 3
    if not hasattr(conf, 'early_stopping_min_delta'):
        conf.early_stopping_min_delta = 1e-4
    
    # Memory monitoring settings
    if not hasattr(conf, 'enable_memory_monitoring'):
        conf.enable_memory_monitoring = True
    if not hasattr(conf, 'memory_report_interval'):
        conf.memory_report_interval = 100
    
    # Model export settings
    if not hasattr(conf, 'export_final_model'):
        conf.export_final_model = True
    if not hasattr(conf, 'export_formats'):
        conf.export_formats = ['pytorch', 'onnx']
    
    return conf


# ============================================================
# MEMORY MONITORING (Feature 1)
# ============================================================
def get_memory_usage():
    """Get current memory usage statistics"""
    memory_stats = {}
    
    # CPU Memory
    process = psutil.Process()
    memory_stats['cpu_ram_mb'] = process.memory_info().rss / (1024 * 1024)
    memory_stats['cpu_ram_percent'] = process.memory_percent()
    
    # GPU Memory
    if torch.cuda.is_available():
        memory_stats['gpu_allocated_mb'] = torch.cuda.memory_allocated() / (1024 * 1024)
        memory_stats['gpu_reserved_mb'] = torch.cuda.memory_reserved() / (1024 * 1024)
        memory_stats['gpu_max_allocated_mb'] = torch.cuda.max_memory_allocated() / (1024 * 1024)
    
    return memory_stats


def log_memory_usage(log_file, step, prefix=""):
    """Log current memory usage"""
    stats = get_memory_usage()
    
    msg = f"{prefix}Step {step} Memory: "
    msg += f"CPU RAM: {stats['cpu_ram_mb']:.1f}MB ({stats['cpu_ram_percent']:.1f}%)"
    
    if 'gpu_allocated_mb' in stats:
        msg += f" | GPU: {stats['gpu_allocated_mb']:.1f}MB / {stats['gpu_reserved_mb']:.1f}MB reserved"
    
    write_log(log_file, msg)
    return stats


def clear_memory():
    """Aggressive memory cleanup"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ============================================================
# EARLY STOPPING (Feature 2)
# ============================================================
class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve"""
    
    def __init__(self, patience=3, min_delta=1e-4, mode='min'):
        """
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for loss (lower is better), 'max' for accuracy
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        
    def __call__(self, score, epoch):
        """
        Returns True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def get_status(self):
        """Get current early stopping status"""
        return {
            'counter': self.counter,
            'patience': self.patience,
            'best_score': self.best_score,
            'best_epoch': self.best_epoch,
            'early_stop': self.early_stop
        }


# ============================================================
# MODEL EXPORT (Feature 3)
# ============================================================
def export_model_pytorch(model, export_path, is_lora, log_file):
    """Export model in PyTorch format"""
    try:
        os.makedirs(export_path, exist_ok=True)
        
        # Save full model state
        model_path = os.path.join(export_path, 'model.pt')
        torch.save(model.state_dict(), model_path)
        
        # Save LoRA adapter separately if applicable
        if is_lora and hasattr(model, 'module'):
            lora_path = os.path.join(export_path, 'lora_adapter')
            os.makedirs(lora_path, exist_ok=True)
            model.module.save_pretrained(lora_path)
            write_log(log_file, f"  ✓ LoRA adapter exported -> {lora_path}")
        
        write_log(log_file, f"  ✓ PyTorch model exported -> {model_path}")
        return True
        
    except Exception as e:
        write_log(log_file, f"  ✗ PyTorch export failed: {str(e)}")
        return False


def export_model_onnx(model, export_path, input_shape, device, log_file):
    """Export model to ONNX format"""
    try:
        os.makedirs(export_path, exist_ok=True)
        
        # Create dummy inputs for tracing
        batch_size, seq_len = input_shape
        dummy_input_ids = torch.randint(0, 1000, (batch_size, seq_len)).to(device)
        dummy_input_mask = torch.ones(batch_size, seq_len).to(device)
        dummy_segment_ids = torch.zeros(batch_size, seq_len).to(device)
        
        model.eval()
        onnx_path = os.path.join(export_path, 'model.onnx')
        
        # Export with dynamic axes
        torch.onnx.export(
            model,
            (True, dummy_input_ids, dummy_input_mask, dummy_segment_ids),
            onnx_path,
            input_names=['input_ids', 'input_mask', 'segment_ids'],
            output_names=['logits'],
            dynamic_axes={
                'input_ids': {0: 'batch_size', 1: 'sequence'},
                'input_mask': {0: 'batch_size', 1: 'sequence'},
                'segment_ids': {0: 'batch_size', 1: 'sequence'},
                'logits': {0: 'batch_size', 1: 'sequence'}
            },
            opset_version=14
        )
        
        write_log(log_file, f"  ✓ ONNX model exported -> {onnx_path}")
        return True
        
    except Exception as e:
        write_log(log_file, f"  ✗ ONNX export failed: {str(e)}")
        write_log(log_file, "    Note: ONNX export may not work with all model architectures")
        return False


def export_final_model(model, saved_model_path, is_lora, device, log_file):
    """Export final trained model in multiple formats"""
    write_log(log_file, "\n" + "="*60)
    write_log(log_file, "EXPORTING FINAL MODEL")
    write_log(log_file, "="*60)
    
    export_base_path = os.path.join(saved_model_path, 'exports')
    
    # Export PyTorch
    if 'pytorch' in conf.export_formats:
        pytorch_path = os.path.join(export_base_path, 'pytorch')
        export_model_pytorch(model, pytorch_path, is_lora, log_file)
    
    # Export ONNX
    if 'onnx' in conf.export_formats:
        onnx_path = os.path.join(export_base_path, 'onnx')
        input_shape = (1, conf.max_seq_length)
        export_model_onnx(model, onnx_path, input_shape, device, log_file)
    
    write_log(log_file, "="*60 + "\n")


# ============================================================
# WEIGHTED LOSS CLASS (Task 2.2)
# ============================================================
class WeightedCoTLoss(nn.Module):
    """70% weight on CoT tokens (instruction+input), 30% on answer tokens (output)"""
    def __init__(self, cot_weight=0.7, answer_weight=0.3, ignore_index=-1):
        super().__init__()
        self.cot_weight = cot_weight
        self.answer_weight = answer_weight
        self.ignore_index = ignore_index
        self.ce_loss = nn.CrossEntropyLoss(reduction='none', ignore_index=ignore_index)
        
    def forward(self, logits, labels, token_type_ids=None):
        """
        Args:
            logits: [batch_size, seq_len, vocab_size]
            labels: [batch_size, seq_len]
            token_type_ids: [batch_size, seq_len] where 0=CoT, 1=answer, -1=ignore
        """
        loss = self.ce_loss(logits.view(-1, logits.shape[-1]), labels.view(-1))
        loss = loss.view(labels.shape)
        
        if token_type_ids is not None:
            weights = torch.ones_like(labels, dtype=torch.float)
            weights[token_type_ids == 0] = self.cot_weight  # 70% for CoT
            weights[token_type_ids == 1] = self.answer_weight  # 30% for answer
            weights[labels == self.ignore_index] = 0.0
            
            weighted_loss = loss * weights
            num_valid = (labels != self.ignore_index).sum().float()
            return weighted_loss.sum() / num_valid if num_valid > 0 else weighted_loss.sum()
        else:
            mask = (labels != self.ignore_index).float()
            return (loss * mask).sum() / mask.sum()


# ============================================================
# ENHANCED CHECKPOINT MANAGEMENT
# ============================================================
def save_checkpoint(model, optimizer, epoch, step, train_loss, val_loss, 
                   checkpoint_path, is_lora, log_file):
    """
    Save complete checkpoint with all training state
    Supports both LoRA and full model saving
    """
    try:
        os.makedirs(checkpoint_path, exist_ok=True)
        
        # Save LoRA adapter if using LoRA
        if is_lora and hasattr(model, 'module'):
            lora_path = os.path.join(checkpoint_path, "lora_adapter")
            os.makedirs(lora_path, exist_ok=True)
            model.module.save_pretrained(lora_path)
            write_log(log_file, f"✓ LoRA adapter saved -> {lora_path}")
        
        # Save full checkpoint with all state
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'step': step,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'is_lora': is_lora,
            'timestamp': datetime.now().isoformat(),
            'config': {
                'learning_rate': conf.learning_rate,
                'batch_size': conf.batch_size,
                'max_seq_length': conf.max_seq_length,
            }
        }
        
        checkpoint_file = os.path.join(checkpoint_path, 'checkpoint.pt')
        torch.save(checkpoint, checkpoint_file)
        
        # Verify save
        if os.path.exists(checkpoint_file):
            file_size = os.path.getsize(checkpoint_file) / (1024 * 1024)  # MB
            write_log(log_file, f"✓ Checkpoint saved ({file_size:.2f} MB) -> {checkpoint_file}")
        else:
            write_log(log_file, f"✗ ERROR: Checkpoint file not found after save!")
            
    except Exception as e:
        write_log(log_file, f"✗ ERROR saving checkpoint: {str(e)}")
        import traceback
        write_log(log_file, traceback.format_exc())


def load_checkpoint(model, optimizer, checkpoint_path, log_file):
    """
    Load checkpoint and restore training state
    Returns: (epoch, step, train_loss, val_loss, is_lora, success)
    """
    checkpoint_file = os.path.join(checkpoint_path, 'checkpoint.pt')
    
    if not os.path.exists(checkpoint_file):
        write_log(log_file, f"No checkpoint found at {checkpoint_path}")
        return 0, 0, 0.0, 0.0, False, False
    
    try:
        write_log(log_file, f"\nLoading checkpoint from {checkpoint_file}")
        checkpoint = torch.load(checkpoint_file, map_location=conf.device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        epoch = checkpoint.get('epoch', 0)
        step = checkpoint.get('step', 0)
        train_loss = checkpoint.get('train_loss', 0.0)
        val_loss = checkpoint.get('val_loss', 0.0)
        is_lora = checkpoint.get('is_lora', False)
        
        write_log(log_file, f"✓ Resumed from epoch {epoch}, step {step}")
        write_log(log_file, f"  Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}")
        if is_lora:
            write_log(log_file, "✓ Checkpoint contains LoRA weights")
        
        return epoch, step, train_loss, val_loss, is_lora, True
        
    except Exception as e:
        write_log(log_file, f"✗ ERROR loading checkpoint: {str(e)}")
        import traceback
        write_log(log_file, traceback.format_exc())
        return 0, 0, 0.0, 0.0, False, False


def find_latest_checkpoint(saved_model_path):
    """Find the most recent checkpoint directory"""
    checkpoint_dirs = glob.glob(os.path.join(saved_model_path, 'step_*'))
    if not checkpoint_dirs:
        return None
    
    # Sort by step number
    checkpoint_dirs.sort(key=lambda x: int(x.split('_')[-1]))
    return checkpoint_dirs[-1]


def cleanup_old_checkpoints(saved_model_path, keep_last_n=3):
    """Keep only the last N checkpoints to save disk space"""
    checkpoint_dirs = glob.glob(os.path.join(saved_model_path, 'step_*'))
    
    if len(checkpoint_dirs) <= keep_last_n:
        return
    
    # Sort by step number
    checkpoint_dirs.sort(key=lambda x: int(x.split('_')[-1]))
    
    # Remove old checkpoints
    for old_checkpoint in checkpoint_dirs[:-keep_last_n]:
        try:
            shutil.rmtree(old_checkpoint)
            print(f"Removed old checkpoint: {old_checkpoint}")
        except Exception as e:
            print(f"Error removing checkpoint {old_checkpoint}: {e}")


# ============================================================
# LORA APPLICATION (Task 2.1)
# ============================================================
def apply_lora(model, log_file):
    """Apply LoRA to the model"""
    if not PEFT_AVAILABLE:
        write_log(log_file, "LoRA not available - training all parameters")
        return model, False
    
    if not conf.use_lora:
        write_log(log_file, "LoRA disabled - training all parameters")
        return model, False
    
    write_log(log_file, "\n" + "="*60)
    write_log(log_file, "TASK 2.1: APPLYING LORA FINE-TUNING")
    write_log(log_file, "="*60)
    write_log(log_file, f"  Rank (r): {conf.lora_r}")
    write_log(log_file, f"  Alpha: {conf.lora_alpha}")
    write_log(log_file, f"  Dropout: {conf.lora_dropout}")
    write_log(log_file, f"  Target modules: {conf.lora_target_modules}")
    
    lora_config = LoraConfig(
        r=conf.lora_r,
        lora_alpha=conf.lora_alpha,
        target_modules=conf.lora_target_modules,
        lora_dropout=conf.lora_dropout,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION
    )
    
    model = get_peft_model(model, lora_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    write_log(log_file, f"\nTrainable params: {trainable_params:,}")
    write_log(log_file, f"Total params: {total_params:,}")
    write_log(log_file, f"Trainable: {100 * trainable_params / total_params:.2f}%")
    write_log(log_file, "="*60 + "\n")
    
    return model, True


# ============================================================
# VALIDATION LOSS COMPUTATION
# ============================================================
def compute_validation_loss(model, valid_features, criterion, device, batch_size=32):
    """Compute validation loss"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    valid_iterator = DataLoader(
        is_training=False, data=valid_features, 
        batch_size=batch_size, shuffle=False
    )
    
    with torch.no_grad():
        for x in valid_iterator:
            input_ids = torch.tensor(x['input_ids']).to(device)
            input_mask = torch.tensor(x['input_mask']).to(device)
            segment_ids = torch.tensor(x['segment_ids']).to(device)
            label = torch.tensor(x['label']).to(device)
            token_type_ids = torch.tensor(x['token_type_ids']).to(device)
            
            logits = model(True, input_ids, input_mask, segment_ids, device=device)
            loss = criterion(logits, label, token_type_ids)
            
            valid_tokens = (label != -1).sum().item()
            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens
    
    model.train()
    return total_loss / total_tokens if total_tokens > 0 else float('inf')


# ============================================================
# HYPERPARAMETER TUNING (Task 2.3)
# ============================================================
def hyperparameter_tuning(train_features, valid_features, log_file):
    """Perform hyperparameter tuning on learning rate and batch size"""
    
    write_log(log_file, "\n" + "="*60)
    write_log(log_file, "TASK 2.3: HYPERPARAMETER TUNING ON FINQA")
    write_log(log_file, "="*60)
    
    results = []
    
    for lr, bs in product(conf.learning_rate_search, conf.batch_size_search):
        write_log(log_file, f"\nTesting: lr={lr}, batch_size={bs}")
        
        try:
            # Create fresh model
            model = Bert_model(
                hidden_size=model_config.hidden_size,
                dropout_rate=conf.dropout_rate
            )
            
            # Apply LoRA
            if conf.use_lora and PEFT_AVAILABLE:
                lora_config = LoraConfig(
                    r=conf.lora_r, lora_alpha=conf.lora_alpha,
                    target_modules=conf.lora_target_modules,
                    lora_dropout=conf.lora_dropout,
                    bias="none", task_type=TaskType.FEATURE_EXTRACTION
                )
                model = get_peft_model(model, lora_config)
            
            model = nn.DataParallel(model)
            model.to(conf.device)
            
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()), lr
            )
            
            criterion = WeightedCoTLoss(
                cot_weight=conf.cot_weight,
                answer_weight=conf.answer_weight
            )
            
            model.train()
            
            # Quick training - convert iterator to list to iterate properly
            train_iterator = DataLoader(
                is_training=True, data=train_features, 
                batch_size=bs, shuffle=True
            )
            
            step_count = 0
            for x in train_iterator:
                if step_count >= conf.tuning_steps:
                    break
                
                input_ids = torch.tensor(x['input_ids']).to(conf.device)
                input_mask = torch.tensor(x['input_mask']).to(conf.device)
                segment_ids = torch.tensor(x['segment_ids']).to(conf.device)
                label = torch.tensor(x['label']).to(conf.device)
                token_type_ids = torch.tensor(x['token_type_ids']).to(conf.device)
                
                optimizer.zero_grad()
                logits = model(True, input_ids, input_mask, segment_ids, device=conf.device)
                loss = criterion(logits, label, token_type_ids)
                loss.backward()
                optimizer.step()
                
                step_count += 1
            
            # Validate
            val_loss = compute_validation_loss(
                model, valid_features, criterion, conf.device, batch_size=bs
            )
            
            write_log(log_file, f"  Validation Loss: {val_loss:.4f}")
            results.append({'learning_rate': lr, 'batch_size': bs, 'val_loss': val_loss})
            
            del model, optimizer
            torch.cuda.empty_cache()
            
        except Exception as e:
            write_log(log_file, f"  ERROR: {str(e)}")
            import traceback
            write_log(log_file, traceback.format_exc())
            results.append({'learning_rate': lr, 'batch_size': bs, 'val_loss': float('inf')})
    
    # Find best
    best_config = min(results, key=lambda x: x['val_loss'])
    
    write_log(log_file, "\n" + "="*60)
    write_log(log_file, "TUNING RESULTS:")
    for r in results:
        write_log(log_file, 
            f"  lr={r['learning_rate']}, bs={r['batch_size']}, val_loss={r['val_loss']:.4f}")
    
    write_log(log_file, f"\nBEST CONFIGURATION:")
    write_log(log_file, f"  Learning Rate: {best_config['learning_rate']}")
    write_log(log_file, f"  Batch Size: {best_config['batch_size']}")
    write_log(log_file, f"  Validation Loss: {best_config['val_loss']:.4f}")
    write_log(log_file, "="*60 + "\n")
    
    return best_config


# ============================================================
# MAIN TRAINING FUNCTION (Task 2.4)
# ============================================================
def train():
    """Main training function with all tasks and enhanced checkpointing"""
    
    # Setup environment
    setup_qubrid_environment()
    
    # Validate and set default config parameters
    validate_and_set_defaults(conf)
    
    # Validate GPU availability and device configuration
    if not hasattr(conf, 'device'):
        conf.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Ensure device is a torch.device object
    if isinstance(conf.device, str):
        conf.device = torch.device(conf.device)
    
    # Check if requested device is available
    if conf.device.type == 'cuda' and not torch.cuda.is_available():
        print("⚠️  WARNING: CUDA requested but not available. Falling back to CPU.")
        conf.device = torch.device('cpu')
    
    # Log device information
    device_info = f"Device: {conf.device}"
    if conf.device.type == 'cuda':
        device_info += f" ({torch.cuda.get_device_name(0)})"
        device_info += f" | CUDA Version: {torch.version.cuda}"
        device_info += f" | Available GPUs: {torch.cuda.device_count()}"
    
    # Create output directories
    if conf.mode == "train":
        model_dir_name = conf.model_save_name + "_" + datetime.now().strftime("%Y%m%d%H%M%S")
        model_dir = os.path.join(conf.output_path, model_dir_name)
        results_path = os.path.join(model_dir, "results")
        saved_model_path = os.path.join(model_dir, "saved_model")
        os.makedirs(saved_model_path, exist_ok=True)
        os.makedirs(results_path, exist_ok=True)
        log_file = os.path.join(results_path, 'log.txt')
    else:
        saved_model_path = os.path.join(conf.output_path, conf.saved_model_path)
        model_dir_name = datetime.now().strftime("%Y%m%d%H%M%S")
        model_dir = os.path.join(conf.output_path, 'inference_only_' + model_dir_name)
        results_path = os.path.join(model_dir, "results")
        os.makedirs(results_path, exist_ok=True)
        log_file = os.path.join(results_path, 'log.txt')
    
    # Log configuration
    write_log(log_file, "="*60)
    write_log(log_file, "FINQA TRAINING WITH FINAREASON-KD")
    write_log(log_file, "="*60)
    write_log(log_file, f"Model: {conf.model_save_name}")
    write_log(log_file, device_info)
    write_log(log_file, f"Output: {model_dir}")
    write_log(log_file, f"Checkpoint every: {conf.checkpoint_every_n_steps} steps")
    write_log(log_file, "="*60 + "\n")
    
    # Load operation and constant lists
    op_list = read_txt(conf.op_list_file, log_file)
    op_list = [op + '(' for op in op_list]
    op_list = ['EOF', 'UNK', 'GO', ')'] + op_list
    
    const_list = read_txt(conf.constant_list_file, log_file)
    const_list = [const.lower().replace('.', '_') for const in const_list]
    
    # Load FiNQA datasets
    write_log(log_file, "\nLoading FiNQA datasets...")
    train_data, train_examples, op_list, const_list = read_examples(
        conf.train_file, tokenizer, op_list, const_list, log_file
    )
    valid_data, valid_examples, op_list, const_list = read_examples(
        conf.valid_file, tokenizer, op_list, const_list, log_file
    )
    test_data, test_examples, op_list, const_list = read_examples(
        conf.test_file, tokenizer, op_list, const_list, log_file
    )
    
    # Convert to features
    write_log(log_file, "\nConverting FiNQA examples to features...")
    kwargs = {
        "examples": train_examples,
        "tokenizer": tokenizer,
        "option": conf.option,
        "is_training": True,
        "max_seq_length": conf.max_seq_length,
    }
    
    train_features = convert_examples_to_features(**kwargs)
    kwargs["examples"] = valid_examples
    kwargs["is_training"] = False
    valid_features = convert_examples_to_features(**kwargs)
    kwargs["examples"] = test_examples
    test_features = convert_examples_to_features(**kwargs)
    
    # Task 2.3: Hyperparameter Tuning
    if conf.enable_hyperparam_tuning:
        best_params = hyperparameter_tuning(train_features, valid_features, log_file)
        conf.learning_rate = best_params['learning_rate']
        conf.batch_size = best_params['batch_size']
    
    # Task 2.1: Create model with LoRA
    write_log(log_file, "\nInitializing model...")
    model = Bert_model(
        hidden_size=model_config.hidden_size,
        dropout_rate=conf.dropout_rate
    )
    
    model, is_lora = apply_lora(model, log_file)
    
    # Use DataParallel only if multiple GPUs are available
    if conf.device.type == 'cuda' and torch.cuda.device_count() > 1:
        write_log(log_file, f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)
    elif conf.device.type == 'cuda':
        write_log(log_file, "Using single GPU")
    else:
        write_log(log_file, "Using CPU (no DataParallel)")
    
    model.to(conf.device)
    
    print_model_info(model, "FiNQA FiNaReason-KD Model")
    
    # Optimizer
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        conf.learning_rate
    )
    
    # Task 2.2: Weighted loss function
    criterion = WeightedCoTLoss(
        cot_weight=conf.cot_weight,
        answer_weight=conf.answer_weight
    )
    
    write_log(log_file, f"\nTASK 2.2: Using Weighted CoT Loss:")
    write_log(log_file, f"  CoT weight: {conf.cot_weight} (70%)")
    write_log(log_file, f"  Answer weight: {conf.answer_weight} (30%)")
    
    # Check for existing checkpoint to resume
    latest_checkpoint = find_latest_checkpoint(saved_model_path)
    start_epoch = 0
    start_step = 0
    
    if latest_checkpoint:
        write_log(log_file, f"\nFound existing checkpoint: {latest_checkpoint}")
        write_log(log_file, "Attempting to resume training...")
        epoch, step, train_loss, val_loss, ckpt_is_lora, success = load_checkpoint(
            model, optimizer, latest_checkpoint, log_file
        )
        if success:
            start_epoch = epoch
            start_step = step
            write_log(log_file, f"✓ Successfully resumed from step {start_step}")
        else:
            write_log(log_file, "✗ Failed to resume, starting from scratch")
    
    # Task 2.4: Training loop with validation monitoring
    model.train()
    
    write_log(log_file, "\n" + "="*60)
    write_log(log_file, f"TASK 2.4: FULL TRAINING RUN ({conf.epoch} EPOCHS)")
    write_log(log_file, "="*60 + "\n")
    
    epoch_metrics = []
    best_val_loss = float('inf')
    
    # Initialize early stopping
    early_stopper = None
    if conf.enable_early_stopping:
        early_stopper = EarlyStopping(
            patience=conf.early_stopping_patience,
            min_delta=conf.early_stopping_min_delta,
            mode='min'
        )
        write_log(log_file, f"Early Stopping enabled: patience={conf.early_stopping_patience}, min_delta={conf.early_stopping_min_delta}")
    
    # Initialize memory monitoring
    if conf.enable_memory_monitoring:
        write_log(log_file, "Memory monitoring enabled")
        log_memory_usage(log_file, 0, "Initial ")
    
    # Initialize variables for exception handling
    epoch = 0
    global_step = start_step
    epoch_loss = 0.0
    epoch_tokens = 0
    
    try:
        for epoch in range(start_epoch, conf.epoch):
            epoch_start = time.time()
            write_log(log_file, f"\n{'='*50}")
            write_log(log_file, f"Epoch {epoch + 1}/{conf.epoch}")
            write_log(log_file, f"{'='*50}")
            
            # Create new iterator for each epoch
            train_iterator = DataLoader(
                is_training=True, data=train_features, 
                batch_size=conf.batch_size, shuffle=True
            )
            
            epoch_loss = 0.0
            epoch_tokens = 0
            
            for batch_idx, x in enumerate(train_iterator):
                input_ids = torch.tensor(x['input_ids']).to(conf.device)
                input_mask = torch.tensor(x['input_mask']).to(conf.device)
                segment_ids = torch.tensor(x['segment_ids']).to(conf.device)
                label = torch.tensor(x['label']).to(conf.device)
                token_type_ids = torch.tensor(x['token_type_ids']).to(conf.device)
                
                optimizer.zero_grad()
                logits = model(True, input_ids, input_mask, segment_ids, device=conf.device)
                loss = criterion(logits, label, token_type_ids)
                
                loss.backward()
                optimizer.step()
                
                valid_tokens = (label != -1).sum().item()
                epoch_loss += loss.item() * valid_tokens
                epoch_tokens += valid_tokens
                global_step += 1
                
                # Periodic loss logging
                if global_step % conf.report_loss == 0:
                    avg_loss = epoch_loss / epoch_tokens if epoch_tokens > 0 else 0
                    write_log(log_file, f"  Step {global_step}: train_loss={avg_loss:.4f}")
                
                # Memory monitoring
                if conf.enable_memory_monitoring and global_step % conf.memory_report_interval == 0:
                    log_memory_usage(log_file, global_step)
                
                # Save checkpoint every N steps
                if global_step % conf.checkpoint_every_n_steps == 0 and conf.save_checkpoints:
                    write_log(log_file, f"\nSaving checkpoint at step {global_step}...")
                    
                    step_checkpoint_path = os.path.join(saved_model_path, f'step_{global_step}')
                    avg_train_loss = epoch_loss / epoch_tokens if epoch_tokens > 0 else 0
                    
                    # Compute validation loss for checkpoint
                    write_log(log_file, "Computing validation loss...")
                    val_loss = compute_validation_loss(
                        model, valid_features, criterion, conf.device, 
                        batch_size=conf.batch_size_test
                    )
                    
                    save_checkpoint(model, optimizer, epoch, global_step,
                                  avg_train_loss, val_loss, step_checkpoint_path, 
                                  is_lora, log_file)
                    
                    # Cleanup old checkpoints
                    cleanup_old_checkpoints(saved_model_path, conf.keep_last_n_checkpoints)
                    
                    # Clear memory after checkpoint
                    clear_memory()
                    
                    model.train()  # Back to training mode
            
            # Epoch summary
            avg_train_loss = epoch_loss / epoch_tokens if epoch_tokens > 0 else 0
            
            write_log(log_file, "\nComputing final validation loss for epoch...")
            val_loss = compute_validation_loss(
                model, valid_features, criterion, conf.device, 
                batch_size=conf.batch_size_test
            )
            
            epoch_time = time.time() - epoch_start
            
            write_log(log_file, f"\nEpoch {epoch + 1} Summary:")
            write_log(log_file, f"  Train Loss: {avg_train_loss:.4f}")
            write_log(log_file, f"  Valid Loss: {val_loss:.4f}")
            write_log(log_file, f"  Time: {epoch_time:.2f}s")
            write_log(log_file, f"  Total Steps: {global_step}")
            
            # Memory usage at end of epoch
            if conf.enable_memory_monitoring:
                mem_stats = log_memory_usage(log_file, global_step, "End of epoch ")
            
            epoch_metrics.append({
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'val_loss': val_loss,
                'time': epoch_time,
                'global_step': global_step
            })
            
            # Check early stopping
            if early_stopper is not None:
                should_stop = early_stopper(val_loss, epoch + 1)
                status = early_stopper.get_status()
                
                if status['counter'] > 0:
                    write_log(log_file, f"  Early Stopping: {status['counter']}/{status['patience']} (best epoch: {status['best_epoch']})")
                
                if should_stop:
                    write_log(log_file, f"\n{'='*60}")
                    write_log(log_file, "EARLY STOPPING TRIGGERED")
                    write_log(log_file, f"  Best epoch: {status['best_epoch']}")
                    write_log(log_file, f"  Best validation loss: {status['best_score']:.4f}")
                    write_log(log_file, f"  No improvement for {status['patience']} epochs")
                    write_log(log_file, f"{'='*60}\n")
                    break
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                write_log(log_file, f"  ✓ New best validation loss!")
                
                best_model_path = os.path.join(saved_model_path, 'best_model')
                save_checkpoint(model, optimizer, epoch + 1, global_step,
                              avg_train_loss, val_loss, best_model_path, 
                              is_lora, log_file)
            
            # Save epoch checkpoint
            epoch_ckpt_path = os.path.join(saved_model_path, f'epoch_{epoch + 1}')
            save_checkpoint(model, optimizer, epoch + 1, global_step,
                          avg_train_loss, val_loss, epoch_ckpt_path,
                          is_lora, log_file)
        
        # Save training history
        history_file = os.path.join(results_path, 'training_history.json')
        with open(history_file, 'w') as f:
            json.dump(epoch_metrics, f, indent=2)
        
        # Export final model
        if conf.export_final_model:
            export_final_model(model, saved_model_path, is_lora, conf.device, log_file)
        
        write_log(log_file, f"\n{'='*60}")
        write_log(log_file, "TRAINING COMPLETE")
        write_log(log_file, f"Best Validation Loss: {best_val_loss:.4f}")
        
        if early_stopper and early_stopper.early_stop:
            write_log(log_file, f"Stopped early at epoch {epoch + 1}")
            write_log(log_file, f"Best model from epoch {early_stopper.best_epoch}")
        
        write_log(log_file, f"Training history: {history_file}")
        write_log(log_file, f"Model saved: {saved_model_path}")
        write_log(log_file, f"Total steps: {global_step}")
        
        # Final memory report
        if conf.enable_memory_monitoring:
            write_log(log_file, "\nFinal Memory Usage:")
            log_memory_usage(log_file, global_step, "Final ")
        
        write_log(log_file, f"{'='*60}\n")
        
    except KeyboardInterrupt:
        write_log(log_file, "\n!!! Training interrupted by user !!!")
        write_log(log_file, "Saving emergency checkpoint...")
        emergency_path = os.path.join(saved_model_path, 'emergency_checkpoint')
        try:
            save_checkpoint(model, optimizer, epoch, global_step,
                           epoch_loss / epoch_tokens if epoch_tokens > 0 else 0.0,
                           0, emergency_path, is_lora, log_file)
            write_log(log_file, f"Emergency checkpoint saved at: {emergency_path}")
        except Exception as save_error:
            write_log(log_file, f"Could not save emergency checkpoint: {save_error}")
        write_log(log_file, f"Resume training by restarting the script.")
        raise
    
    except Exception as e:
        write_log(log_file, f"\n!!! Training crashed: {str(e)} !!!")
        import traceback
        write_log(log_file, traceback.format_exc())
        write_log(log_file, "Saving emergency checkpoint...")
        emergency_path = os.path.join(saved_model_path, 'emergency_checkpoint')
        try:
            save_checkpoint(model, optimizer, epoch, global_step,
                           epoch_loss / epoch_tokens if epoch_tokens > 0 else 0.0,
                           0, emergency_path, is_lora, log_file)
            write_log(log_file, f"Emergency checkpoint saved at: {emergency_path}")
        except Exception as save_error:
            write_log(log_file, f"Could not save emergency checkpoint: {save_error}")
        raise


if __name__ == "__main__":
    train()