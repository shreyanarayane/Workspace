#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Universal Quick Start Script for FiNQA Training
Works on BOTH Local System and Qubrid Platform
"""

import os
import sys
import subprocess

def check_python_version():
    """Check Python version"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print(f"❌ Python 3.7+ required. You have {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro}")
    return True

def install_dependencies():
    """Install required packages"""
    print("\nInstalling dependencies...")
    packages = ['torch', 'transformers', 'peft', 'tqdm', 'numpy']
    
    for package in packages:
        try:
            __import__(package)
            print(f"  ✅ {package} already installed")
        except ImportError:
            print(f"  📦 Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
            print(f"  ✅ {package} installed")

def check_gpu():
    """Check GPU availability"""
    print("\nChecking GPU...")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"  ✅ GPU: {gpu_name}")
            print(f"  ✅ Memory: {memory:.2f} GB")
            
            if memory < 8:
                print(f"  ⚠️  Warning: Less than 8GB GPU memory")
                print(f"     Consider reducing batch size")
            return True
        else:
            print(f"  ⚠️  No GPU detected - training will be slow!")
            return False
    except Exception as e:
        print(f"  ❌ Error checking GPU: {e}")
        return False

def check_files():
    """Check for required files"""
    print("\nChecking files...")
    
    # Detect environment
    is_qubrid = os.path.exists('/workspace')
    base_dir = '/workspace' if is_qubrid else os.getcwd()
    
    print(f"  📍 Location: {'Qubrid' if is_qubrid else 'Local'}")
    print(f"  📂 Base directory: {base_dir}")
    
    # Check Python files
    python_files = ['main.py', 'config.py', 'utils.py', 'Model.py']
    missing_python = []
    
    print("\n  Python files:")
    for file in python_files:
        path = os.path.join(base_dir, file)
        if os.path.exists(path):
            print(f"    ✅ {file}")
        else:
            print(f"    ❌ {file} - MISSING!")
            missing_python.append(file)
    
    # Check data files
    data_files = ['finqa_train.jsonl', 'finqa_dev.jsonl', 'finqa_test.jsonl']
    missing_data = []
    
    print("\n  Data files:")
    for file in data_files:
        path = os.path.join(base_dir, file)
        if os.path.exists(path):
            size = os.path.getsize(path) / (1024 * 1024)
            print(f"    ✅ {file} ({size:.2f} MB)")
        else:
            print(f"    ❌ {file} - MISSING!")
            missing_data.append(file)
    
    # Check optional files
    optional_files = ['private_test.jsonl']
    print("\n  Optional files:")
    for file in optional_files:
        path = os.path.join(base_dir, file)
        if os.path.exists(path):
            size = os.path.getsize(path) / (1024 * 1024)
            print(f"    ✅ {file} ({size:.2f} MB)")
        else:
            print(f"    ℹ️  {file} - not found (optional)")
    
    # Report missing files
    all_good = True
    if missing_python:
        print("\n  ❌ Missing Python files:")
        for file in missing_python:
            print(f"     - {file}")
        all_good = False
    
    if missing_data:
        print("\n  ❌ Missing data files:")
        for file in missing_data:
            print(f"     - {file}")
        print("\n  Please upload your FiNQA data files to:", base_dir)
        all_good = False
    
    # Auto-create operation and constant lists
    print("\n  Auto-generating files:")
    op_file = os.path.join(base_dir, 'operation_list.txt')
    const_file = os.path.join(base_dir, 'constant_list.txt')
    
    if not os.path.exists(op_file):
        print(f"    📝 Creating operation_list.txt...")
        try:
            from config import create_finqa_lists
            create_finqa_lists(base_dir)
            print(f"    ✅ operation_list.txt created")
            print(f"    ✅ constant_list.txt created")
        except:
            print(f"    ⚠️  Will be created when training starts")
    else:
        print(f"    ✅ operation_list.txt exists")
        print(f"    ✅ constant_list.txt exists")
    
    return all_good

def create_output_structure():
    """Create output directory"""
    is_qubrid = os.path.exists('/workspace')
    base_dir = '/workspace' if is_qubrid else os.getcwd()
    output_dir = os.path.join(base_dir, 'output')
    
    print("\nCreating output directory...")
    os.makedirs(output_dir, exist_ok=True)
    print(f"  ✅ {output_dir}")

def show_next_steps(all_checks_passed):
    """Show what to do next"""
    print("\n" + "="*60)
    
    if all_checks_passed:
        print("🎉 SETUP COMPLETE - READY TO TRAIN!")
        print("="*60)
        print("\nTo start training, run:")
        print("  python main.py")
        print("\nThe training will:")
        print("  1. Tune hyperparameters (learning rate & batch size)")
        print("  2. Train with LoRA for 5 epochs")
        print("  3. Save checkpoints every 500 steps")
        print("  4. Save best model based on validation loss")
        print("\nYour model will be saved in: output/")
    else:
        print("⚠️  SETUP INCOMPLETE")
        print("="*60)
        print("\nPlease fix the issues above and run this script again:")
        print("  python quickstart.py")
    
    print("="*60 + "\n")

def main():
    """Main setup function"""
    print("\n" + "="*60)
    print("FiNQA Training - Quick Start Setup")
    print("Works on both Local and Qubrid!")
    print("="*60 + "\n")
    
    # Run all checks
    checks = {
        'Python version': check_python_version(),
        'GPU': check_gpu()
    }
    
    # Install dependencies
    try:
        install_dependencies()
        checks['Dependencies'] = True
    except Exception as e:
        print(f"❌ Error installing dependencies: {e}")
        checks['Dependencies'] = False
    
    # Check files
    checks['Files'] = check_files()
    
    # Create output structure
    try:
        create_output_structure()
        checks['Output directory'] = True
    except Exception as e:
        print(f"❌ Error creating output directory: {e}")
        checks['Output directory'] = False
    
    # Summary
    print("\n" + "="*60)
    print("SETUP SUMMARY")
    print("="*60)
    for check, passed in checks.items():
        status = "✅" if passed else "❌"
        print(f"{status} {check}")
    
    all_passed = all(checks.values())
    show_next_steps(all_passed)
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())