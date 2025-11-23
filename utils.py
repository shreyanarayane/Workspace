#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Utility functions for FiNQA dataset training with weighted CoT loss
Supports FiNQA JSONL format with instruction, input, output structure
"""

import json
import logging
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Dict, Any, Tuple
import re


def write_log(log_file, message):
    """Write message to both log file and console"""
    print(message)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(message + '\n')


def read_txt(file_path, log_file):
    """Read text file and return list of lines"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
        write_log(log_file, f"✓ Loaded {len(lines)} lines from {file_path}")
        return lines
    except Exception as e:
        write_log(log_file, f"✗ Error reading {file_path}: {str(e)}")
        return []


def read_jsonl(file_path, log_file):
    """Read JSONL file and return list of JSON objects"""
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        write_log(log_file, f"✗ Error parsing line {line_num}: {str(e)}")
        write_log(log_file, f"✓ Loaded {len(data)} examples from {file_path}")
        return data
    except Exception as e:
        write_log(log_file, f"✗ Error reading {file_path}: {str(e)}")
        return []


def extract_table_from_input(input_text):
    """
    Extract table data from FiNQA input format
    Returns: (context_text, table_data)
    """
    # Split by "Table:" marker if present
    if "Table:" in input_text:
        parts = input_text.split("Table:", 1)
        context = parts[0].replace("Context (pre_text):", "").replace("Context (post_text):", "").strip()
        table_text = parts[1].strip()
        return context, table_text
    else:
        # No table, just context
        context = input_text.replace("Context (pre_text):", "").replace("Context (post_text):", "").strip()
        return context, ""


def identify_cot_tokens_finqa(full_text, answer_text):
    """
    Identify CoT vs answer tokens for FiNQA format.
    In FiNQA, we consider the question+context as CoT (reasoning),
    and the final answer as the answer section.
    
    Args:
        full_text: Complete text (instruction + input + output)
        answer_text: The output/answer part
    
    Returns:
        token_types: List of 0 (CoT) or 1 (answer) for approximate positions
    """
    # Find where answer starts in the full text
    answer_start_pos = full_text.find(answer_text)
    
    if answer_start_pos == -1:
        # Answer not found, treat everything as CoT
        return 0, len(full_text)
    
    return answer_start_pos, len(full_text)


def parse_finqa_example(example: Dict[str, Any], tokenizer, op_list, const_list):
    """
    Parse a single FiNQA example.
    
    FiNQA Format:
    {
        "instruction": "Answer the question using...",
        "input": "Filename: ...\nContext: ...\nTable: ...\nQuestion: ...",
        "output": "39.9%"
    }
    """
    instruction = example.get('instruction', '')
    input_text = example.get('input', '')
    output = example.get('output', '')
    
    # Extract components from input
    context_text, table_text = extract_table_from_input(input_text)
    
    # Extract question if present
    question = ""
    if "Question:" in input_text:
        question = input_text.split("Question:")[-1].strip()
    
    # Build full text for training
    # Format: Instruction + Input (context + table + question) + Answer
    full_text = f"{instruction}\n\n{input_text}\n\nAnswer: {output}"
    
    # For CoT weighting: everything before "Answer:" is CoT, the answer itself gets lower weight
    cot_end_pos, text_end_pos = identify_cot_tokens_finqa(full_text, output)
    
    return {
        'id': example.get('id', f'finqa_{hash(input_text) % 10000}'),
        'text': full_text,
        'instruction': instruction,
        'input': input_text,
        'output': output,
        'context': context_text,
        'table': table_text,
        'question': question,
        'cot_end_pos': cot_end_pos,
        'text_length': text_end_pos
    }


def read_examples(input_path, tokenizer, op_list, const_list, log_file):
    """
    Read FiNQA examples from JSONL file.
    
    Returns:
        data: List of raw examples
        examples: List of parsed example dicts
        op_list: Updated operation list
        const_list: Updated constant list
    """
    write_log(log_file, f"\nReading FiNQA examples from: {input_path}")
    
    # Read JSONL file
    raw_data = read_jsonl(input_path, log_file)
    
    if not raw_data:
        write_log(log_file, "✗ No data loaded!")
        return [], [], op_list, const_list
    
    # Parse examples
    examples = []
    data = []
    
    for idx, raw_example in enumerate(raw_data):
        try:
            parsed = parse_finqa_example(raw_example, tokenizer, op_list, const_list)
            parsed['index'] = idx
            
            examples.append(parsed)
            data.append(raw_example)
            
        except Exception as e:
            write_log(log_file, f"✗ Error parsing example {idx}: {str(e)}")
            continue
    
    write_log(log_file, f"✓ Successfully parsed {len(examples)} FiNQA examples")
    
    return data, examples, op_list, const_list


def convert_examples_to_features(examples, tokenizer, option, is_training, 
                                 max_seq_length=512):
    """
    Convert FiNQA examples to features for model input.
    
    Returns:
        List of feature dicts with:
        - input_ids
        - input_mask
        - segment_ids
        - label (for training)
        - token_type_ids (0=CoT/reasoning, 1=answer)
        - filename_id
        - ind
    """
    features = []
    
    for ex_index, example in enumerate(examples):
        try:
            # Tokenize full text
            full_text = example['text']
            tokens = tokenizer.tokenize(full_text)
            
            # Truncate if too long
            if len(tokens) > max_seq_length - 2:
                tokens = tokens[:(max_seq_length - 2)]
            
            # Add special tokens
            tokens = ['[CLS]'] + tokens + ['[SEP]']
            
            # Convert to IDs
            input_ids = tokenizer.convert_tokens_to_ids(tokens)
            
            # Create attention mask
            input_mask = [1] * len(input_ids)
            
            # Segment IDs (all 0 for single sequence)
            segment_ids = [0] * len(input_ids)
            
            # Padding
            padding_length = max_seq_length - len(input_ids)
            input_ids += [0] * padding_length
            input_mask += [0] * padding_length
            segment_ids += [0] * padding_length
            
            # Token type IDs for weighted loss
            # Approximate: tokens before answer position are CoT (0), answer tokens are (1)
            token_type_ids = [0]  # [CLS]
            
            # Tokenize to find approximate split point
            answer_text = example.get('output', '')
            answer_tokens = tokenizer.tokenize(answer_text)
            
            # Estimate where answer starts in token sequence
            # Everything before answer is CoT (0), answer is (1)
            answer_start_token = len(tokens) - len(answer_tokens) - 1
            if answer_start_token < 1:
                answer_start_token = len(tokens) - 5  # Conservative estimate
            
            for i in range(1, len(tokens) - 1):
                if i < answer_start_token:
                    token_type_ids.append(0)  # CoT tokens
                else:
                    token_type_ids.append(1)  # Answer tokens
            
            token_type_ids.append(1)  # [SEP] considered as answer
            token_type_ids += [-1] * padding_length  # Padding ignored
            
            # Labels for training (next token prediction)
            if is_training:
                label = input_ids[1:] + [-1]  # Shift left, pad with -1
            else:
                label = [-1] * max_seq_length
            
            # Create feature dict
            feature = {
                'input_ids': input_ids,
                'input_mask': input_mask,
                'segment_ids': segment_ids,
                'label': label,
                'token_type_ids': token_type_ids,
                'filename_id': example.get('id', f'ex_{ex_index}'),
                'ind': ex_index
            }
            
            features.append(feature)
            
        except Exception as e:
            print(f"Error converting example {ex_index}: {str(e)}")
            continue
    
    print(f"Converted {len(features)} FiNQA examples to features")
    return features


class DataLoader:
    """
    Custom data loader for batching.
    """
    def __init__(self, is_training, data, batch_size, shuffle=True):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.is_training = is_training
        self.current_idx = 0
        
        if shuffle:
            self.indices = np.random.permutation(len(data))
        else:
            self.indices = np.arange(len(data))
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self.current_idx >= len(self.data):
            raise StopIteration
        
        # Get batch indices
        end_idx = min(self.current_idx + self.batch_size, len(self.data))
        batch_indices = self.indices[self.current_idx:end_idx]
        
        # Gather batch data
        batch = {
            'input_ids': [],
            'input_mask': [],
            'segment_ids': [],
            'label': [],
            'token_type_ids': [],
            'filename_id': [],
            'ind': []
        }
        
        for idx in batch_indices:
            example = self.data[idx]
            for key in batch.keys():
                batch[key].append(example[key])
        
        self.current_idx = end_idx
        return batch
    
    def reset(self):
        """Reset iterator"""
        self.current_idx = 0
        if self.shuffle:
            self.indices = np.random.permutation(len(self.data))


def retrieve_evaluate(all_logits, all_filename_id, all_ind, 
                     output_file, ground_truth_file, topn=1):
    """
    Evaluate predictions and compute metrics for FiNQA.
    
    Args:
        all_logits: Model predictions
        all_filename_id: Example IDs
        all_ind: Example indices
        output_file: Where to save predictions
        ground_truth_file: Original data file
        topn: Top-N accuracy
    
    Returns:
        String with evaluation results
    """
    # Load ground truth
    ground_truth = read_jsonl(ground_truth_file, "temp_log.txt")
    gt_dict = {i: ex for i, ex in enumerate(ground_truth)}
    
    # Process predictions
    predictions = []
    correct = 0
    total = 0
    
    for logits, file_id, ind in zip(all_logits, all_filename_id, all_ind):
        # Get top prediction (simplified - you may need more sophisticated decoding)
        pred_idx = np.argmax(logits, axis=-1) if len(np.array(logits).shape) > 1 else np.argmax(logits)
        
        # Get ground truth
        if ind in gt_dict:
            gt_example = gt_dict[ind]
            gt_answer = gt_example.get('output', '')
            
            predictions.append({
                'id': file_id,
                'index': ind,
                'prediction': str(pred_idx),
                'ground_truth': gt_answer,
            })
            
            total += 1
            # Simple matching (you may need fuzzy matching for percentages)
            if str(pred_idx) == str(gt_answer) or gt_answer in str(pred_idx):
                correct += 1
    
    # Save predictions
    with open(output_file, 'w') as f:
        json.dump(predictions, f, indent=2)
    
    # Compute metrics
    accuracy = (correct / total * 100) if total > 0 else 0
    
    result_str = f"""
    FiNQA Evaluation Results:
    -------------------------
    Total Examples: {total}
    Correct: {correct}
    Accuracy: {accuracy:.2f}%
    Predictions saved to: {output_file}
    """
    
    return result_str


def count_parameters(model):
    """Count trainable parameters in model"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_training_args(args_dict, save_path):
    """Save training arguments to JSON"""
    with open(save_path, 'w') as f:
        json.dump(args_dict, f, indent=2)


def load_training_args(load_path):
    """Load training arguments from JSON"""
    with open(load_path, 'r') as f:
        return json.load(f)