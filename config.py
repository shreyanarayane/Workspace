#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Configuration file for FiNQA training on Qubrid platform
Updated for finqa_train, finqa_dev, finqa_test, private_test datasets
"""

import torch
import os


class Parameters:
    def __init__(self):
        # ============================================================
        # MODE SETTINGS
        # ============================================================
        self.mode = "train"  # "train" or "test"
        
        # ============================================================
        # MODEL SETTINGS
        # ============================================================
        self.pretrained_model = "bert"  # "bert" or "roberta"
        self.model_size = "bert-base-uncased"  # or "bert-large-uncased", "roberta-base"
        
        # ============================================================
        # LORA SETTINGS (Task 2.1)
        # ============================================================
        self.use_lora = True  # Enable LoRA fine-tuning
        self.lora_r = 8  # LoRA rank (lower = fewer parameters)
        self.lora_alpha = 16  # LoRA scaling factor
        self.lora_dropout = 0.1  # Dropout for LoRA layers
        self.lora_target_modules = ["query", "value"]  # Which layers to apply LoRA
        # Options: ["query", "key", "value", "dense"] for BERT
        
        # ============================================================
        # WEIGHTED LOSS SETTINGS (Task 2.2)
        # ============================================================
        self.use_weighted_loss = True  # Enable weighted CoT loss
        self.cot_weight = 0.7  # 70% weight on CoT tokens (question+context+reasoning)
        self.answer_weight = 0.3  # 30% weight on answer tokens (output)
        
        # ============================================================
        # HYPERPARAMETER TUNING SETTINGS (Task 2.3)
        # ============================================================
        self.enable_hyperparam_tuning = True  # Set to False to skip tuning
        self.tuning_steps = 100  # Steps per hyperparameter configuration
        
        # Hyperparameter search space
        self.learning_rate_search = [1e-5, 5e-5, 1e-4]  # Reduced for faster tuning
        self.batch_size_search = [8, 16]  # Adjusted for FiNQA complexity
        
        # Default values (will be updated after tuning)
        self.learning_rate = 5e-5
        self.batch_size = 16
        self.batch_size_test = 32
        
        # ============================================================
        # TRAINING SETTINGS (Task 2.4)
        # ============================================================
        self.epoch = 5  # Number of epochs (3-5 as per requirements)
        self.dropout_rate = 0.1
        self.max_seq_length = 512  # Maximum sequence length for FiNQA
        
        # Optimizer settings
        self.optimizer = "adam"
        self.weight_decay = 0.01
        self.adam_epsilon = 1e-8
        self.max_grad_norm = 1.0
        
        # Learning rate schedule
        self.warmup_steps = 500
        self.warmup_proportion = 0.1
        
        # ============================================================
        # LOGGING AND CHECKPOINTING
        # ============================================================
        self.report = 500  # Save checkpoint every N steps
        self.report_loss = 50  # Log loss every N steps
        self.topn = 1  # Top-N accuracy
        
        # Checkpoint settings
        self.save_checkpoints = True  # Enable checkpoint saving
        self.checkpoint_every_n_steps = 500  # Save checkpoint every N steps
        self.keep_last_n_checkpoints = 3  # Keep only last N checkpoints to save space
        
        # ============================================================
        # DATA PATHS - FINQA SPECIFIC
        # ============================================================
        # FiNQA dataset files (JSONL format)
        self.train_file = "/workspace/data/finqa_train.jsonl"
        self.valid_file = "/workspace/data/finqa_dev.jsonl"  # Using finqa_dev as validation
        self.test_file = "/workspace/data/finqa_test.jsonl"
        self.private_test_file = "/workspace/data/private_test.jsonl"  # Additional test set
        
        # Operation and constant lists (for FiNQA numerical reasoning)
        self.op_list_file = "/workspace/data/operation_list.txt"
        self.constant_list_file = "/workspace/data/constant_list.txt"
        
        # Output paths
        self.output_path = "/workspace/output"
        self.model_save_name = "finqa_finareason_kd"
        
        # For inference mode
        self.saved_model_path = "finqa_finareason_kd_20240101000000/saved_model"
        
        # ============================================================
        # DEVICE SETTINGS
        # ============================================================
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.n_gpu = torch.cuda.device_count()
        
        # ============================================================
        # DATASET SPECIFIC SETTINGS
        # ============================================================
        self.option = "finqa"  # Dataset option
        
        # FiNQA specific settings
        self.include_table_data = True  # Include table information
        self.max_table_rows = 20  # Maximum table rows to include
        
        # ============================================================
        # QUBRID PLATFORM SPECIFIC
        # ============================================================
        # Qubrid typically provides GPU resources
        # Adjust based on your allocated resources
        self.use_mixed_precision = True  # For faster training on compatible GPUs
        self.gradient_accumulation_steps = 1  # Increase if OOM
        
        # Logging level
        self.log_level = "INFO"
        
        # Memory optimization for FiNQA (has long sequences)
        self.optimize_memory = True
        
    def validate_paths(self):
        """Validate that all required FiNQA paths exist"""
        paths_to_check = [
            self.train_file,
            self.valid_file,
            self.test_file,
        ]
        
        # Optional: private_test
        if os.path.exists(self.private_test_file):
            paths_to_check.append(self.private_test_file)
        
        missing_paths = []
        for path in paths_to_check:
            if not os.path.exists(path):
                missing_paths.append(path)
        
        if missing_paths:
            print("⚠️  WARNING: Following FiNQA paths do not exist:")
            for path in missing_paths:
                print(f"   - {path}")
            print("\nPlease update config.py with correct paths for your Qubrid workspace")
            return False
        
        return True
    
    def print_config(self):
        """Print current configuration"""
        print("\n" + "="*60)
        print("FINQA TRAINING CONFIGURATION")
        print("="*60)
        for attr, value in self.__dict__.items():
            if not attr.startswith('_'):
                print(f"{attr:30s} = {value}")
        print("="*60 + "\n")


# Create global parameters object
parameters = Parameters()


# ============================================================
# FINQA SPECIFIC OPERATIONS AND CONSTANTS
# ============================================================
FINQA_OPERATION_LIST = """
add
subtract
multiply
divide
exp
greater
table_sum
table_average
table_max
table_min
table_lookup
percentage
ratio
difference
"""

FINQA_CONSTANT_LIST = """
const_1
const_2
const_3
const_10
const_100
const_1000
const_m1
const_0
const_pi
const_e
"""

def create_finqa_lists(output_dir="/workspace/data"):
    """Helper function to create FiNQA operation and constant lists"""
    os.makedirs(output_dir, exist_ok=True)
    
    op_file = os.path.join(output_dir, "operation_list.txt")
    const_file = os.path.join(output_dir, "constant_list.txt")
    
    if not os.path.exists(op_file):
        with open(op_file, 'w') as f:
            f.write(FINQA_OPERATION_LIST.strip())
        print(f"✓ Created {op_file}")
    else:
        print(f"✓ {op_file} already exists")
    
    if not os.path.exists(const_file):
        with open(const_file, 'w') as f:
            f.write(FINQA_CONSTANT_LIST.strip())
        print(f"✓ Created {const_file}")
    else:
        print(f"✓ {const_file} already exists")


# ============================================================
# QUBRID PLATFORM HELPER FOR FINQA
# ============================================================
def setup_qubrid_environment():
    """
    Setup function for Qubrid platform with FiNQA dataset
    Call this at the start of your training script
    """
    print("\n" + "="*60)
    print("QUBRID PLATFORM SETUP - FINQA TRAINING")
    print("="*60)
    
    # Check GPU availability
    if torch.cuda.is_available():
        print(f"✓ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"✓ Number of GPUs: {torch.cuda.device_count()}")
        print(f"✓ CUDA Version: {torch.version.cuda}")
        print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("⚠️  No GPU detected - training will be slow!")
    
    # Create operation and constant lists if they don't exist
    print("\nChecking FiNQA operation/constant lists...")
    create_finqa_lists()
    
    # Check FiNQA data paths
    print("\nChecking FiNQA data paths...")
    if parameters.validate_paths():
        print("✓ All FiNQA data files validated")
    else:
        print("⚠️  Some FiNQA data files are missing - please upload:")
        print("   - finqa_train.jsonl")
        print("   - finqa_dev.jsonl")
        print("   - finqa_test.jsonl")
        print("   - private_test.jsonl (optional)")
    
    # Create output directory
    os.makedirs(parameters.output_path, exist_ok=True)
    print(f"✓ Output directory: {parameters.output_path}")
    
    print("="*60 + "\n")
    
    return parameters


if __name__ == "__main__":
    # Test configuration
    setup_qubrid_environment()
    parameters.print_config()