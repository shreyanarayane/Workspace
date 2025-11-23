#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data preparation script for FiNaReason-KD training
Helps convert and validate your data to the correct format
"""

import json
import os
from typing import List, Dict
import argparse


def create_example_data(output_dir="/workspace/data", num_examples=100):
    """
    Create example training data in the correct format
    """
    print("Creating example data...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Example financial reasoning questions
    examples = [
        {
            "id": f"example_{i:04d}",
            "question": "What is the percentage increase in revenue?",
            "context": f"In 2020, revenue was ${100 + i}M. In 2021, revenue was ${120 + i}M.",
            "reasoning": f"Let's think step by step. First, calculate the difference: ${120 + i}M - ${100 + i}M = $20M. Then, calculate percentage: ($20M / ${100 + i}M) × 100 = {20 * 100 / (100 + i):.2f}%. Therefore, the revenue increased by {20 * 100 / (100 + i):.2f}%.",
            "answer": f"{20 * 100 / (100 + i):.2f}%",
            "program": [f"subtract({120 + i}, {100 + i})", "divide(#0, #1)", "multiply(#1, 100)"]
        }
        for i in range(num_examples)
    ]
    
    # Split into train/valid/test (70/15/15)
    train_size = int(0.7 * num_examples)
    valid_size = int(0.15 * num_examples)
    
    train_data = examples[:train_size]
    valid_data = examples[train_size:train_size + valid_size]
    test_data = examples[train_size + valid_size:]
    
    # Save as JSONL
    for split, data in [('train', train_data), ('valid', valid_data), ('test', test_data)]:
        output_file = os.path.join(output_dir, f"{split}.jsonl")
        with open(output_file, 'w') as f:
            for example in data:
                f.write(json.dumps(example) + '\n')
        print(f"✓ Created {output_file} ({len(data)} examples)")
    
    # Create operation and constant lists
    operations = [
        "add", "subtract", "multiply", "divide", "exp", "greater",
        "table_sum", "table_average", "table_max", "table_min"
    ]
    
    constants = [
        "const_1", "const_2", "const_3", "const_100", 
        "const_1000", "const_m1"
    ]
    
    op_file = os.path.join(output_dir, "operation_list.txt")
    with open(op_file, 'w') as f:
        f.write('\n'.join(operations))
    print(f"✓ Created {op_file}")
    
    const_file = os.path.join(output_dir, "constant_list.txt")
    with open(const_file, 'w') as f:
        f.write('\n'.join(constants))
    print(f"✓ Created {const_file}")
    
    print(f"\n✓ Example data created successfully!")
    print(f"  Train: {len(train_data)} examples")
    print(f"  Valid: {len(valid_data)} examples")
    print(f"  Test: {len(test_data)} examples")


def validate_jsonl(file_path):
    """
    Validate JSONL file format
    """
    print(f"\nValidating {file_path}...")
    
    if not os.path.exists(file_path):
        print(f"✗ File not found: {file_path}")
        return False
    
    required_fields = ['id', 'question', 'context', 'reasoning', 'answer']
    errors = []
    warnings = []
    
    with open(file_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            
            try:
                data = json.loads(line)
                
                # Check required fields
                missing_fields = [field for field in required_fields if field not in data]
                if missing_fields:
                    errors.append(f"Line {line_num}: Missing fields {missing_fields}")
                
                # Check field types
                if 'id' in data and not isinstance(data['id'], str):
                    warnings.append(f"Line {line_num}: 'id' should be string")
                
                if 'reasoning' in data and not data['reasoning']:
                    warnings.append(f"Line {line_num}: Empty 'reasoning' field")
                
                if 'answer' in data and not data['answer']:
                    warnings.append(f"Line {line_num}: Empty 'answer' field")
                    
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_num}: Invalid JSON - {str(e)}")
    
    # Report results
    if errors:
        print(f"✗ Found {len(errors)} errors:")
        for error in errors[:10]:  # Show first 10
            print(f"  {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more errors")
        return False
    
    if warnings:
        print(f"⚠️  Found {len(warnings)} warnings:")
        for warning in warnings[:10]:
            print(f"  {warning}")
        if len(warnings) > 10:
            print(f"  ... and {len(warnings) - 10} more warnings")
    
    print(f"✓ File is valid!")
    return True


def convert_to_jsonl(input_file, output_file):
    """
    Convert various formats to JSONL
    
    Supports:
    - JSON array: [{"id": ..., "question": ...}, ...]
    - CSV: with headers id,question,context,reasoning,answer
    """
    print(f"\nConverting {input_file} to JSONL...")
    
    if input_file.endswith('.json'):
        # Load JSON array
        with open(input_file, 'r') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            print("✗ JSON file should contain an array of objects")
            return False
        
        # Write as JSONL
        with open(output_file, 'w') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
        
        print(f"✓ Converted {len(data)} examples to {output_file}")
        return True
    
    elif input_file.endswith('.csv'):
        import csv
        
        with open(input_file, 'r') as f:
            reader = csv.DictReader(f)
            data = list(reader)
        
        # Write as JSONL
        with open(output_file, 'w') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
        
        print(f"✓ Converted {len(data)} examples to {output_file}")
        return True
    
    else:
        print(f"✗ Unsupported file format: {input_file}")
        print("  Supported: .json, .csv")
        return False


def analyze_data(file_path):
    """
    Analyze JSONL data and show statistics
    """
    print(f"\nAnalyzing {file_path}...")
    
    if not os.path.exists(file_path):
        print(f"✗ File not found: {file_path}")
        return
    
    examples = []
    with open(file_path, 'r') as f:
        for line in f:
            if line.strip():
                try:
                    examples.append(json.loads(line))
                except:
                    pass
    
    if not examples:
        print("✗ No valid examples found")
        return
    
    # Statistics
    total = len(examples)
    
    # Text lengths
    question_lengths = [len(ex.get('question', '')) for ex in examples]
    context_lengths = [len(ex.get('context', '')) for ex in examples]
    reasoning_lengths = [len(ex.get('reasoning', '')) for ex in examples]
    answer_lengths = [len(ex.get('answer', '')) for ex in examples]
    
    print(f"\n{'='*60}")
    print(f"DATASET STATISTICS")
    print(f"{'='*60}")
    print(f"Total examples: {total}")
    print(f"\nAverage lengths:")
    print(f"  Question:  {sum(question_lengths) / total:.0f} characters")
    print(f"  Context:   {sum(context_lengths) / total:.0f} characters")
    print(f"  Reasoning: {sum(reasoning_lengths) / total:.0f} characters")
    print(f"  Answer:    {sum(answer_lengths) / total:.0f} characters")
    
    print(f"\nTotal text per example:")
    total_lengths = [q + c + r + a for q, c, r, a in 
                     zip(question_lengths, context_lengths, reasoning_lengths, answer_lengths)]
    print(f"  Average:   {sum(total_lengths) / total:.0f} characters")
    print(f"  Max:       {max(total_lengths)} characters")
    print(f"  Min:       {min(total_lengths)} characters")
    
    # Estimate tokens (rough: 4 chars per token)
    avg_tokens = sum(total_lengths) / total / 4
    print(f"\nEstimated tokens per example: {avg_tokens:.0f}")
    
    if avg_tokens > 512:
        print(f"⚠️  WARNING: Average exceeds 512 tokens (max_seq_length)")
        print(f"  Consider increasing max_seq_length or truncating examples")
    
    # Check reasoning/answer split
    reasoning_to_answer_ratio = [
        len(ex.get('reasoning', '')) / max(len(ex.get('answer', '')), 1)
        for ex in examples
    ]
    avg_ratio = sum(reasoning_to_answer_ratio) / total
    print(f"\nReasoning to Answer ratio: {avg_ratio:.2f}")
    print(f"  (Higher = more CoT reasoning relative to answer)")
    
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='Data preparation for FiNaReason-KD')
    parser.add_argument('command', choices=['create', 'validate', 'convert', 'analyze'],
                       help='Command to run')
    parser.add_argument('--input', help='Input file path')
    parser.add_argument('--output', help='Output file path')
    parser.add_argument('--num-examples', type=int, default=100,
                       help='Number of examples to create (for create command)')
    parser.add_argument('--data-dir', default='/workspace/data',
                       help='Data directory (for create command)')
    
    args = parser.parse_args()
    
    if args.command == 'create':
        create_example_data(args.data_dir, args.num_examples)
    
    elif args.command == 'validate':
        if not args.input:
            print("✗ --input required for validate command")
            return
        validate_jsonl(args.input)
    
    elif args.command == 'convert':
        if not args.input or not args.output:
            print("✗ --input and --output required for convert command")
            return
        convert_to_jsonl(args.input, args.output)
    
    elif args.command == 'analyze':
        if not args.input:
            print("✗ --input required for analyze command")
            return
        analyze_data(args.input)


if __name__ == '__main__':
    # If run without arguments, create example data
    import sys
    if len(sys.argv) == 1:
        print("FiNaReason-KD Data Preparation Tool")
        print("=" * 60)
        print("\nUsage:")
        print("  python prepare_data.py create                    # Create example data")
        print("  python prepare_data.py validate --input file.jsonl")
        print("  python prepare_data.py convert --input file.json --output file.jsonl")
        print("  python prepare_data.py analyze --input file.jsonl")
        print("\nCreating example data by default...")
        create_example_data()
    else:
        main()