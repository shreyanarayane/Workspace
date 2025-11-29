#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CORRECTED Utility functions for FiNQA dataset with CoT reasoning in output field
Properly handles the format where:
  - "instruction" + "input" = Context/Question (CoT tokens - 70% weight)
  - "output" = Full reasoning steps (CoT tokens - 70% weight)
  - "original_output" = Final answer only (Answer tokens - 30% weight)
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


def extract_final_answer_from_cot(cot_output):
    """
    Extract the final answer from CoT reasoning output.
    Looks for patterns like "Final Answer: 37.5%" or just returns last line
    """
    if not cot_output:
        return ""
    
    # Look for "Final Answer:" pattern
    if "Final Answer:" in cot_output:
        final_part = cot_output.split("Final Answer:")[-1].strip()
        # Take first line after "Final Answer:"
        final_answer = final_part.split('\n')[0].strip()
        return final_answer
    
    # Fallback: return last non-empty line
    lines = [l.strip() for l in cot_output.split('\n') if l.strip()]
    return lines[-1] if lines else ""


def parse_finqa_example(example: Dict[str, Any], tokenizer, op_list, const_list):
    """
    Parse a single FiNQA example with CoT reasoning.
    
    CORRECTED Format:
    {
        "instruction": "Answer the question using...",
        "input": "Filename: ...\nContext: ...\nTable: ...\nQuestion: ...",
        "output": "Let me analyze step-by-step:\n\nStep 1: ...\n...\nFinal Answer: 37.5%",
        "original_output": "37.5%"  // The ground truth final answer
    }
    
    For weighted loss:
    - instruction + input = CoT tokens (70% weight) - these are context/question
    - output (reasoning steps) = CoT tokens (70% weight) - these are reasoning
    - original_output (final answer) = Answer tokens (30% weight) - this is the answer
    """
    instruction = example.get('instruction', '')
    input_text = example.get('input', '')
    cot_reasoning = example.get('output', '')  # Full CoT reasoning
    final_answer = example.get('original_output', '')  # Ground truth answer
    
    # If original_output is missing, try to extract from output
    if not final_answer:
        final_answer = extract_final_answer_from_cot(cot_reasoning)
    
    # Build full training text:
    # Format: [CLS] Instruction + Input + CoT Reasoning + "Answer: " + Final Answer [SEP]
    # 
    # Token type assignment:
    # - Instruction + Input = 0 (CoT - 70%)
    # - CoT Reasoning = 0 (CoT - 70%)  
    # - "Answer: " + Final Answer = 1 (Answer - 30%)
    
    full_text = f"{instruction}\n\n{input_text}\n\nReasoning:\n{cot_reasoning}\n\nAnswer: {final_answer}"
    
    return {
        'id': example.get('id', f'finqa_{hash(input_text) % 100000}'),
        'text': full_text,
        'instruction': instruction,
        'input': input_text,
        'cot_reasoning': cot_reasoning,
        'final_answer': final_answer,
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
    CORRECTED: Convert FiNQA examples with CoT to features.
    
    Tokenization strategy:
    1. Tokenize instruction + input (context/question) -> CoT tokens (0)
    2. Tokenize CoT reasoning steps -> CoT tokens (0)
    3. Tokenize "Answer: " + final answer -> Answer tokens (1)
    
    This gives 70% weight to context+reasoning, 30% to final answer.
    """
    features = []
    
    for ex_index, example in enumerate(examples):
        try:
            instruction = example['instruction']
            input_text = example['input']
            cot_reasoning = example.get('cot_reasoning', '')
            final_answer = example.get('final_answer', '')
            
            # === CORRECTED: Tokenize parts separately ===
            
            # Part 1: Instruction + Input (CoT - context/question)
            context_text = f"{instruction}\n\n{input_text}"
            context_tokens = tokenizer.tokenize(context_text)
            
            # Part 2: CoT Reasoning (CoT - reasoning steps)
            reasoning_prefix = "\n\nReasoning:\n"
            reasoning_prefix_tokens = tokenizer.tokenize(reasoning_prefix)
            cot_tokens = tokenizer.tokenize(cot_reasoning)
            
            # Part 3: Final Answer (Answer - the actual prediction)
            answer_prefix = "\n\nAnswer: "
            answer_prefix_tokens = tokenizer.tokenize(answer_prefix)
            answer_tokens = tokenizer.tokenize(final_answer)
            
            # Combine all parts
            # [CLS] + Context + Reasoning_prefix + CoT + Answer_prefix + Answer + [SEP]
            tokens = (
                ['[CLS]'] + 
                context_tokens + 
                reasoning_prefix_tokens + 
                cot_tokens + 
                answer_prefix_tokens + 
                answer_tokens + 
                ['[SEP]']
            )
            
            # Calculate token positions for weighting
            pos = 1  # After [CLS]
            context_end = pos + len(context_tokens)
            reasoning_prefix_end = context_end + len(reasoning_prefix_tokens)
            cot_end = reasoning_prefix_end + len(cot_tokens)
            answer_prefix_end = cot_end + len(answer_prefix_tokens)
            answer_end = answer_prefix_end + len(answer_tokens)
            
            # Truncate if too long (prioritize keeping the answer)
            if len(tokens) > max_seq_length:
                # Keep: [CLS] + truncated_context + answer_part + [SEP]
                keep_answer = len(answer_prefix_tokens) + len(answer_tokens) + 2  # +2 for [CLS] and [SEP]
                available_for_context = max_seq_length - keep_answer - 1  # -1 for spacing
                
                # Truncate context+reasoning proportionally
                total_cot_tokens = len(context_tokens) + len(reasoning_prefix_tokens) + len(cot_tokens)
                if total_cot_tokens > available_for_context:
                    # Keep proportional amounts
                    context_keep = int(len(context_tokens) * available_for_context / total_cot_tokens)
                    cot_keep = available_for_context - context_keep - len(reasoning_prefix_tokens)
                    
                    context_tokens = context_tokens[:max(1, context_keep)]
                    cot_tokens = cot_tokens[:max(1, cot_keep)]
                
                tokens = (
                    ['[CLS]'] + 
                    context_tokens + 
                    reasoning_prefix_tokens + 
                    cot_tokens + 
                    answer_prefix_tokens + 
                    answer_tokens + 
                    ['[SEP]']
                )
                
                # Recalculate positions
                pos = 1
                context_end = pos + len(context_tokens)
                reasoning_prefix_end = context_end + len(reasoning_prefix_tokens)
                cot_end = reasoning_prefix_end + len(cot_tokens)
                answer_prefix_end = cot_end + len(answer_prefix_tokens)
                answer_end = answer_prefix_end + len(answer_tokens)
            
            # Convert to IDs
            input_ids = tokenizer.convert_tokens_to_ids(tokens)
            
            # Attention mask
            input_mask = [1] * len(input_ids)
            
            # Segment IDs (all 0 for single sequence)
            segment_ids = [0] * len(input_ids)
            
            # === CORRECTED: Token type IDs with proper weighting ===
            token_type_ids = []
            for i in range(len(tokens)):
                if i == 0:  # [CLS]
                    token_type_ids.append(0)  # CoT
                elif i < answer_prefix_end:  # Context + Reasoning + "Answer: "
                    token_type_ids.append(0)  # CoT tokens (70% weight)
                elif i < answer_end:  # Final answer tokens
                    token_type_ids.append(1)  # Answer tokens (30% weight)
                else:  # [SEP]
                    token_type_ids.append(1)  # Answer
            
            # Padding
            padding_length = max_seq_length - len(input_ids)
            input_ids += [tokenizer.pad_token_id or 0] * padding_length
            input_mask += [0] * padding_length
            segment_ids += [0] * padding_length
            token_type_ids += [-1] * padding_length  # Padding ignored
            
            # Labels for training (shifted for next-token prediction)
            if is_training:
                label = input_ids[1:] + [tokenizer.pad_token_id or 0]
                label = [label[i] if input_mask[i] == 1 else -1 for i in range(len(label))]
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
            
            # Debug: Print first example
            if ex_index == 0:
                print("\n=== DEBUG: First Example Tokenization ===")
                print(f"Total tokens: {len(tokens)}")
                print(f"Context tokens: 1 to {context_end}")
                print(f"CoT reasoning tokens: {context_end} to {cot_end}")
                print(f"Answer tokens: {answer_prefix_end} to {answer_end}")
                print(f"Token type breakdown:")
                print(f"  CoT (0): {sum(1 for t in token_type_ids if t == 0)} tokens")
                print(f"  Answer (1): {sum(1 for t in token_type_ids if t == 1)} tokens")
                print(f"Sample tokens: {tokens[:20]}...{tokens[-10:]}")
                print("=" * 50)
            
        except Exception as e:
            print(f"Error converting example {ex_index}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"✓ Converted {len(features)} FiNQA examples to features")
    return features


class DataLoader:
    """Custom data loader for batching"""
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
        
        end_idx = min(self.current_idx + self.batch_size, len(self.data))
        batch_indices = self.indices[self.current_idx:end_idx]
        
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
                     output_file, ground_truth_file, tokenizer, topn=1):
    """
    Evaluate predictions with proper decoding for FiNQA.
    """
    # Load ground truth
    ground_truth = read_jsonl(ground_truth_file, "temp_log.txt")
    gt_dict = {i: ex for i, ex in enumerate(ground_truth)}
    
    predictions = []
    correct = 0
    total = 0
    
    for logits, file_id, ind in zip(all_logits, all_filename_id, all_ind):
        try:
            logits_array = np.array(logits)
            
            # Get predicted token IDs (greedy decoding)
            if len(logits_array.shape) == 2:
                pred_token_ids = np.argmax(logits_array, axis=-1)
            else:
                pred_token_ids = logits_array
            
            # Decode to text
            pred_text = tokenizer.decode(pred_token_ids, skip_special_tokens=True)
            
            # Extract answer portion (after "Answer:")
            if "Answer:" in pred_text:
                pred_answer = pred_text.split("Answer:")[-1].strip()
            else:
                pred_answer = pred_text.strip()
            
            # Get ground truth
            if ind in gt_dict:
                gt_example = gt_dict[ind]
                # Use original_output if available, else extract from output
                gt_answer = gt_example.get('original_output', '')
                if not gt_answer:
                    gt_answer = extract_final_answer_from_cot(gt_example.get('output', ''))
                
                gt_answer = gt_answer.strip()
                
                predictions.append({
                    'id': file_id,
                    'index': ind,
                    'prediction': pred_answer,
                    'ground_truth': gt_answer,
                })
                
                total += 1
                
                # Answer matching
                pred_clean = pred_answer.replace('%', '').replace(',', '').strip()
                gt_clean = gt_answer.replace('%', '').replace(',', '').strip()
                
                # Exact match
                if pred_clean == gt_clean:
                    correct += 1
                else:
                    # Numeric match with tolerance
                    try:
                        pred_num = float(pred_clean)
                        gt_num = float(gt_clean)
                        if abs(pred_num - gt_num) < 0.01:
                            correct += 1
                    except:
                        pass
                        
        except Exception as e:
            print(f"Error evaluating example {ind}: {str(e)}")
            continue
    
    # Save predictions
    with open(output_file, 'w') as f:
        json.dump(predictions, f, indent=2)
    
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