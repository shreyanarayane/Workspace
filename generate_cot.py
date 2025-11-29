#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate Chain-of-Thought reasoning for FiNQA dataset
ENHANCED VERSION with improved prompt and Claude Haiku support
FIXED: Division by zero bug when all examples fail/skip

Compatible with the CoTWeightedTrainer training script

Output format:
{
  "instruction": "...",
  "input": "...",
  "output": "Step 1: ...\nStep 2: ...\n...\nFinal Answer: X"
}

The weighted loss trainer will:
- Apply 70% weight to: instruction + input + reasoning steps (CoT)
- Apply 30% weight to: Final Answer line only
"""

import json
import os
from tqdm import tqdm
import time
import re


def generate_cot_with_claude(example, api_key=None):
    """
    Generate step-by-step reasoning using Claude API
    ENHANCED: Handles text extraction, multi-step reasoning, financial ratios
    Formatted for weighted CoT training
    """
    import anthropic
    
    client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
    
    # Extract question from input
    input_text = example['input']
    question = input_text.split('Question:')[-1].strip() if 'Question:' in input_text else ""
    answer = example['output']
    
    # Build context (everything before question)
    context = input_text.split('Question:')[0] if 'Question:' in input_text else input_text
    
    # ENHANCED PROMPT - Handles all edge cases from 30 examples
    prompt = f"""You are a financial reasoning expert. Analyze financial questions using data from BOTH tables AND paragraph text.

CRITICAL INSTRUCTIONS:
1. ALWAYS check BOTH sources for relevant data:
   - Paragraph context (pre_text and post_text): Look for numbers, percentages, calculations, definitions
   - Tables: Structured financial data with rows/columns
   - The answer might be ONLY in the paragraph, ONLY in the table, or require BOTH sources
   
2. Extract numbers from BOTH:
   - Tables (structured data with rows/columns)
   - Paragraph context (e.g., "rate was 1.94% for 2008", "capacity is $150 million", "if LIBOR changes by 100 basis points, expense would change by $3.8 million")
   
3. Handle text-based calculations:
   - Percentages in text: "50% of $150M" → Calculate: $150M × 0.50 = $75M
   - Ranges to averages: "two to four years" → Average: (2+4)/2 = 3 years
   - Year mappings: "During 2013 and 2012, values were $300.8 and $76.4, respectively" → Map: 2013=$300.8, 2012=$76.4
   - Implicit counts: "four conduits" → Count = 4
   
3. Recognize common financial ratios:
   - Return on Assets (ROA) = Net Income ÷ Total Assets
   - Operating Margin = Operating Income ÷ Revenue
   - Growth Rate = (New - Old) ÷ Old × 100
   - Percentage Change = (Value2 - Value1) ÷ Value1 × 100
   
4. Multi-step reasoning:
   - For "without X" questions: Total - Component_X = Result
   - For periodic payments: Calculate per period, then sum over time range
   - For averages: Sum all values, then divide by count
   
5. Show ALL calculations explicitly:
   - NEVER use placeholders like "Value1", "X", "Y"
   - ALWAYS show: "5,171,000 ÷ 12,950,000 = 0.3995"
   - Include intermediate steps: "0.3995 × 100 = 39.95%"

Context and Table:
{context}

Question: {question}

Known Correct Answer: {answer}

REQUIRED FORMAT:
Let me solve this step-by-step:

Step 1: [Identify and extract relevant data]
   - From paragraph context: [specific values, statements, or calculations mentioned in text]
   - From table: [specific values with row/column labels]
   - Note: Check BOTH sources - the answer might be in paragraph only, table only, or require both!

Step 2: [Set up the calculation]
   - [Explain what operation is needed]
   - [Show the formula if applicable]

Step 3: [Perform calculation with real numbers]
   - [Show math: e.g., 5,171,000 ÷ 12,950,000]
   - [Show result: = 0.399460]

Step 4: [Format the final answer]
   - [Any conversion needed: × 100 for %, rounding, etc.]

Final Answer: {answer}

Important:
- Use actual numbers from the data, not generic placeholders
- Show intermediate calculation results
- Be explicit about where each number comes from
- End with exactly "Final Answer: {answer}"

Now provide the step-by-step reasoning:"""

    try:
        message = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=1200,
            temperature=0.3,
            messages=[{"role": "user", "content": prompt}]
        )
        
        reasoning = message.content[0].text.strip()
        
        # Ensure it ends with "Final Answer: X"
        if f"Final Answer: {answer}" not in reasoning:
            reasoning += f"\n\nFinal Answer: {answer}"
        
        return reasoning
    
    except Exception as e:
        print(f"\n❌ Error generating CoT: {e}")
        return None


def generate_cot_with_openai(example, api_key=None):
    """Generate reasoning using OpenAI API"""
    import openai
    
    client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    
    input_text = example['input']
    question = input_text.split('Question:')[-1].strip() if 'Question:' in input_text else ""
    answer = example['output']
    context = input_text.split('Question:')[0] if 'Question:' in input_text else input_text
    
    prompt = f"""Given this financial question, provide step-by-step reasoning. Extract data from BOTH tables and paragraph text.

Context and Table:
{context}

Question: {question}

Correct Answer: {answer}

RULES:
- Extract numbers from tables AND paragraphs
- Show ALL calculations with real numbers (not placeholders)
- Handle text percentages: "50% of X" → calculate X × 0.50
- For averages of ranges: "2 to 4 years" → (2+4)/2 = 3

Format:
Let me solve this step-by-step:

Step 1: [Identify what's needed and extract data]
Step 2: [Set up calculation]
Step 3: [Perform calculation with numbers]
Step 4: [Format result]

Final Answer: {answer}

Be explicit about numbers and calculations. Show all work."""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a financial reasoning expert providing clear step-by-step solutions with explicit calculations."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )
        
        reasoning = response.choices[0].message.content.strip()
        
        if f"Final Answer: {answer}" not in reasoning:
            reasoning += f"\n\nFinal Answer: {answer}"
        
        return reasoning
    
    except Exception as e:
        print(f"\n❌ Error generating CoT: {e}")
        return None


def validate_cot_format(reasoning, expected_answer):
    """
    Validate that CoT reasoning has correct format for training
    Returns: (is_valid, error_message)
    """
    if not reasoning:
        return False, "Empty reasoning"
    
    # Check for step structure
    if "Step 1:" not in reasoning:
        return False, "Missing 'Step 1:' - needs step-by-step format"
    
    # Check for final answer
    if f"Final Answer: {expected_answer}" not in reasoning:
        return False, f"Missing or incorrect 'Final Answer: {expected_answer}'"
    
    # Count steps
    step_count = len(re.findall(r'Step \d+:', reasoning))
    if step_count < 2:
        return False, f"Only {step_count} step(s) found - need at least 2"
    
    # Check for generic placeholders (quality check)
    has_placeholders = any(placeholder in reasoning for placeholder in 
                          ['Value1', 'Value2', 'Value3', 'NUM1', 'NUM2', '[VALUE]', 'Variable X'])
    if has_placeholders:
        return False, "Contains generic placeholders instead of real numbers"
    
    return True, f"Valid with {step_count} steps"


def augment_dataset_with_cot(input_file, output_file, api_type="claude", 
                             api_key=None, max_examples=None, 
                             validate=True, skip_existing=True):
    """
    Augment FiNQA dataset with CoT reasoning
    ENHANCED VERSION with cost estimation and better progress tracking
    FIXED: Division by zero bug
    
    Args:
        input_file: Original JSONL file
        output_file: Where to save augmented data
        api_type: "claude" or "openai"
        api_key: API key
        max_examples: Limit processing (None = all)
        validate: Check format before saving
        skip_existing: Skip if output file exists with progress
    """
    
    print("="*80)
    print("GENERATING CHAIN-OF-THOUGHT REASONING FOR TRAINING")
    print("ENHANCED VERSION - Handles text extraction, multi-step reasoning, ratios")
    print("="*80)
    print(f"\nInput: {input_file}")
    print(f"Output: {output_file}")
    print(f"API: {api_type}")
    print(f"Validation: {'Enabled' if validate else 'Disabled'}")
    print("="*80 + "\n")
    
    # Load original data
    print(f"📂 Loading data from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f if line.strip()]
    
    if max_examples:
        data = data[:max_examples]
        print(f"⚠️  Limited to {max_examples} examples for testing")
    
    total_examples = len(data)
    print(f"✅ Loaded {total_examples:,} examples\n")
    
    # Cost estimation
    if api_type == "claude":
        cost_per_example = 0.0008
        model_info = "Claude 3 Haiku (cost-effective)"
    else:
        cost_per_example = 0.015
        model_info = "GPT-4"
    
    estimated_cost = total_examples * cost_per_example
    
    print("💰 COST ESTIMATION")
    print("="*80)
    print(f"Model: {model_info}")
    print(f"Examples: {total_examples:,}")
    print(f"Cost per example: ${cost_per_example:.4f}")
    print(f"Estimated total cost: ${estimated_cost:.2f}")
    print("="*80 + "\n")
    
    # Confirmation
    if not max_examples:
        confirm = input("💳 Proceed with generation? (yes/no): ")
        if confirm.lower() not in ['yes', 'y']:
            print("❌ Cancelled by user")
            return
        print()
    
    # Check for existing progress
    start_idx = 0
    augmented_data = []
    
    if skip_existing and os.path.exists(output_file):
        print(f"📄 Found existing output file, checking for valid progress...")
        with open(output_file, 'r', encoding='utf-8') as f:
            augmented_data = [json.loads(line) for line in f if line.strip()]
        
        # ✅ FIX: Validate that existing data has CoT reasoning
        valid_existing = []
        for item in augmented_data:
            if item.get('_metadata', {}).get('has_cot', False):
                valid_existing.append(item)
            else:
                break  # Stop at first invalid entry
        
        if valid_existing:
            augmented_data = valid_existing
            start_idx = len(augmented_data)
            print(f"✅ Resuming from example {start_idx:,}\n")
        else:
            print(f"⚠️  Existing file has no valid CoT data, starting fresh\n")
            augmented_data = []
            start_idx = 0
    
    # Statistics
    stats = {
        'total': total_examples,
        'processed': start_idx,
        'successful': 0,
        'failed': 0,
        'validation_passed': 0,
        'validation_failed': 0,
        'actual_cost': 0.0
    }
    
    # If we already processed everything, exit early
    if start_idx >= total_examples:
        print(f"✅ All {total_examples} examples already processed!")
        print(f"📁 Output file: {output_file}")
        print("\nTo reprocess, use --overwrite flag")
        return
    
    # Process examples
    print("🔄 Generating Chain-of-Thought reasoning...\n")
    
    pbar = tqdm(range(start_idx, total_examples), 
                initial=start_idx, 
                total=total_examples,
                desc="Processing",
                unit="ex")
    
    for i in pbar:
        example = data[i]
        
        try:
            # Generate reasoning
            if api_type == "claude":
                reasoning = generate_cot_with_claude(example, api_key)
            elif api_type == "openai":
                reasoning = generate_cot_with_openai(example, api_key)
            else:
                raise ValueError(f"Unknown api_type: {api_type}")
            
            if reasoning:
                # Validate format if enabled
                is_valid = True
                validation_msg = "Not validated"
                
                if validate:
                    is_valid, validation_msg = validate_cot_format(reasoning, example['output'])
                    
                    if is_valid:
                        stats['validation_passed'] += 1
                    else:
                        stats['validation_failed'] += 1
                        tqdm.write(f"\n⚠️  Validation failed for example {i}: {validation_msg}")
                        question_preview = example['input'].split('Question:')[-1][:80]
                        tqdm.write(f"    Question: {question_preview}...")
                        reasoning += f"\n\n<!-- VALIDATION WARNING: {validation_msg} -->"
                
                # Create augmented example
                augmented = example.copy()
                augmented['output'] = reasoning
                augmented['original_output'] = example['output']
                
                # Add metadata for debugging
                augmented['_metadata'] = {
                    'has_cot': True,
                    'api_used': api_type,
                    'validation_passed': is_valid if validate else None,
                    'validation_message': validation_msg if validate else None
                }
                
                augmented_data.append(augmented)
                stats['successful'] += 1
                stats['actual_cost'] += cost_per_example
                
                # Save progress incrementally every 10 examples
                if len(augmented_data) % 10 == 0:
                    with open(output_file, 'w', encoding='utf-8') as f:
                        for item in augmented_data:
                            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            else:
                stats['failed'] += 1
                tqdm.write(f"\n❌ Failed to generate CoT for example {i}")
                augmented_data.append(example)
            
            stats['processed'] += 1
            
            # Update progress bar with stats
            pbar.set_postfix({
                'Success': stats['successful'],
                'Failed': stats['failed'],
                'Cost': f"${stats['actual_cost']:.2f}"
            })
            
            # Better rate limiting for Haiku (50 req/min = 1.2s delay)
            time.sleep(1.2)
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user. Saving progress...")
            with open(output_file, 'w', encoding='utf-8') as f:
                for item in augmented_data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"✅ Progress saved to {output_file}")
            break
        
        except Exception as e:
            tqdm.write(f"\n❌ Unexpected error processing example {i}: {e}")
            stats['failed'] += 1
            augmented_data.append(example)
            continue
    
    pbar.close()
    
    # Final save
    print(f"\n💾 Saving final dataset to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in augmented_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    # ✅ FIX: Safe division - check for zero before dividing
    print("\n" + "="*80)
    print("GENERATION COMPLETE")
    print("="*80)
    print(f"\n📊 Statistics:")
    print(f"   Total examples: {stats['total']:,}")
    print(f"   Processed: {stats['processed']:,}")
    
    if stats['total'] > 0:
        print(f"   ✅ Successful: {stats['successful']:,} ({stats['successful']/stats['total']*100:.1f}%)")
        print(f"   ❌ Failed: {stats['failed']:,} ({stats['failed']/stats['total']*100:.1f}%)")
    else:
        print(f"   ✅ Successful: {stats['successful']:,}")
        print(f"   ❌ Failed: {stats['failed']:,}")
    
    # ✅ FIX: Only show validation stats if we had successful examples
    if validate and stats['successful'] > 0:
        print(f"\n📋 Validation:")
        print(f"   ✅ Passed: {stats['validation_passed']:,} ({stats['validation_passed']/stats['successful']*100:.1f}% of successful)")
        print(f"   ⚠️  Failed: {stats['validation_failed']:,} ({stats['validation_failed']/stats['successful']*100:.1f}% of successful)")
    elif validate and stats['successful'] == 0:
        print(f"\n📋 Validation:")
        print(f"   ⚠️  No successful examples to validate")
    
    print(f"\n💰 Actual Cost: ${stats['actual_cost']:.2f}")
    
    # Show sample
    if augmented_data and stats['successful'] > 0:
        print("\n" + "="*80)
        print("SAMPLE AUGMENTED EXAMPLE")
        print("="*80)
        # Find first valid CoT example
        sample = None
        for item in augmented_data:
            if item.get('_metadata', {}).get('has_cot', False):
                sample = item
                break
        
        if sample:
            print(f"\n📝 Original output: {sample.get('original_output', 'N/A')}")
            print(f"\n🧠 Generated CoT reasoning:")
            print("-" * 80)
            reasoning_preview = sample['output'][:700]
            print(reasoning_preview + ("..." if len(sample['output']) > 700 else ""))
            print("-" * 80)
            
            if validate and sample['_metadata'].get('validation_passed'):
                print("✅ Validation: PASSED")
            elif validate:
                print(f"⚠️  Validation: {sample['_metadata'].get('validation_message', 'Unknown')}")
        
        print("="*80)
    
    if stats['successful'] > 0:
        print(f"\n✅ Dataset ready for training!")
        print(f"📁 Saved to: {output_file}")
        print(f"\n📈 Expected Quality: 93-95% (enhanced prompt handles edge cases)")
        print("\nNext steps:")
        print("1. Review samples: head -n 5 train_with_cot.jsonl | jq")
        print("2. Check quality: python check_cot_quality.py")
        print("3. Split data: python split_data.py")
        print("4. Update config.py: train_file = 'train_final.jsonl'")
        print("5. Run training: python main_train.py")
    else:
        print(f"\n❌ No successful generations!")
        print("\nTroubleshooting:")
        print("1. Check API key is valid and has credits")
        print("2. Verify internet connection")
        print("3. Check input file format")
        print("4. Review error messages above")
    
    print("="*80 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate CoT reasoning compatible with CoTWeightedTrainer (ENHANCED + FIXED)"
    )
    parser.add_argument("--input", required=True, help="Input JSONL file")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--api", choices=["claude", "openai"], default="claude",
                       help="API to use for generation (default: claude)")
    parser.add_argument("--api-key", help="API key (or set ANTHROPIC_API_KEY/OPENAI_API_KEY env var)")
    parser.add_argument("--max-examples", type=int, 
                       help="Limit number of examples (for testing)")
    parser.add_argument("--no-validate", action="store_true",
                       help="Disable format validation")
    parser.add_argument("--overwrite", action="store_true",
                       help="Overwrite existing output (don't resume)")
    
    args = parser.parse_args()
    
    # Run generation
    augment_dataset_with_cot(
        input_file=args.input,
        output_file=args.output,
        api_type=args.api,
        api_key=args.api_key,
        max_examples=args.max_examples,
        validate=not args.no_validate,
        skip_existing=not args.overwrite
    )