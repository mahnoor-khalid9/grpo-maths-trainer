"""
Prepare NuminaMath-CoT Data for GRPO Training

This script processes the raw NuminaMath-CoT dataset and formats it for GRPO training:
1. Loads raw JSONL data
2. Formats into conversation format
3. Extracts ground truth answers
4. Creates train/val/test splits
5. Saves in optimized format

Usage:
    python data/prepare_data.py --output_dir ./data/processed

Arguments:
    --output_dir: Where to save processed data (default: ./data/processed)
    --train_size: Number of training samples (default: all)
    --val_size: Number of validation samples (default: 1000)
    --seed: Random seed (default: 42)
"""

import json
import re
import argparse
from pathlib import Path
from typing import Dict, List
import random
from tqdm import tqdm


def extract_boxed_answer(solution: str) -> str:
    """
    Extract the final answer from \\boxed{} format
    
    Args:
        solution: The full solution text
        
    Returns:
        Extracted answer or empty string if not found
    """
    # Pattern to match \\boxed{...}
    pattern = r'\\boxed\{([^}]+)\}'
    matches = re.findall(pattern, solution)
    
    if matches:
        # Return the last boxed answer (usually the final answer)
        return matches[-1].strip()
    
    return ""


def format_for_training(example: Dict) -> Dict:
    """
    Format a single example for training
    
    Args:
        example: Raw example from dataset
        
    Returns:
        Formatted example with prompt, solution, and answer
    """
    problem = example['problem'].strip()
    solution = example['solution'].strip()
    source = example.get('source', 'unknown')
    
    # Extract ground truth answer
    answer = extract_boxed_answer(solution)
    
    # Format as conversation
    # This is the format expected by most modern LLMs
    formatted = {
        'prompt': problem,
        'solution': solution,
        'answer': answer,
        'source': source,
        'messages': [
            {'role': 'user', 'content': problem},
            {'role': 'assistant', 'content': solution}
        ]
    }
    
    return formatted


def create_splits(
    data: List[Dict],
    train_size: int = None,
    val_size: int = 1000,
    test_size: int = 1000,
    seed: int = 42
) -> tuple:
    """
    Split data into train/val/test sets
    
    Args:
        data: List of all examples
        train_size: Number of training samples (None = use all remaining)
        val_size: Number of validation samples
        test_size: Number of test samples
        seed: Random seed for reproducibility
        
    Returns:
        train_data, val_data, test_data
    """
    random.seed(seed)
    
    # Shuffle data
    shuffled = data.copy()
    random.shuffle(shuffled)
    
    # Create splits
    test_data = shuffled[:test_size]
    val_data = shuffled[test_size:test_size + val_size]
    
    if train_size is None:
        train_data = shuffled[test_size + val_size:]
    else:
        train_data = shuffled[test_size + val_size:test_size + val_size + train_size]
    
    return train_data, val_data, test_data


def prepare_data(args):
    """Main data preparation function"""
    
    print("=" * 80)
    print("Preparing NuminaMath-CoT Data for GRPO Training")
    print("=" * 80)
    
    # Setup paths
    raw_data_path = Path("./data/raw/numina_math_cot.jsonl")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load raw data
    print(f"\n📂 Loading data from: {raw_data_path}")
    data = []
    with open(raw_data_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading"):
            data.append(json.loads(line))
    
    print(f"✅ Loaded {len(data):,} examples")
    
    # Format data
    print("\n🔄 Formatting data...")
    formatted_data = []
    skipped = 0
    
    for example in tqdm(data, desc="Formatting"):
        try:
            formatted = format_for_training(example)
            
            # Skip examples without extractable answers
            if not formatted['answer']:
                skipped += 1
                continue
                
            formatted_data.append(formatted)
        except Exception as e:
            skipped += 1
            continue
    
    print(f"✅ Formatted {len(formatted_data):,} examples")
    if skipped > 0:
        print(f"⚠️  Skipped {skipped:,} examples (no valid answer)")
    
    # Create splits
    print("\n📊 Creating train/val/test splits...")
    train_data, val_data, test_data = create_splits(
        formatted_data,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed
    )
    
    print(f"  Train: {len(train_data):,} examples")
    print(f"  Val:   {len(val_data):,} examples")
    print(f"  Test:  {len(test_data):,} examples")
    
    # Save data
    print("\n💾 Saving processed data...")
    
    # Save train
    train_path = output_dir / "train.jsonl"
    with open(train_path, 'w', encoding='utf-8') as f:
        for example in train_data:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    print(f"✅ Train data saved to: {train_path}")
    
    # Save val
    val_path = output_dir / "val.jsonl"
    with open(val_path, 'w', encoding='utf-8') as f:
        for example in val_data:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    print(f"✅ Val data saved to: {val_path}")
    
    # Save test
    test_path = output_dir / "test.jsonl"
    with open(test_path, 'w', encoding='utf-8') as f:
        for example in test_data:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    print(f"✅ Test data saved to: {test_path}")
    
    # Analyze and save statistics
    print("\n📈 Dataset Statistics:")
    print("-" * 40)
    
    # Source distribution in train set
    source_counts = {}
    for example in train_data:
        source = example['source']
        source_counts[source] = source_counts.get(source, 0) + 1
    
    print("\nSource distribution (train set):")
    for source, count in sorted(source_counts.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / len(train_data)) * 100
        print(f"  {source:20s}: {count:8,} ({percentage:5.2f}%)")
    
    # Answer length statistics
    answer_lengths = [len(ex['answer']) for ex in train_data]
    print(f"\nAnswer length statistics:")
    print(f"  Mean: {sum(answer_lengths) / len(answer_lengths):.1f} chars")
    print(f"  Min:  {min(answer_lengths)} chars")
    print(f"  Max:  {max(answer_lengths)} chars")
    
    # Save metadata
    metadata = {
        'dataset': 'NuminaMath-CoT',
        'total_examples': len(formatted_data),
        'train_size': len(train_data),
        'val_size': len(val_data),
        'test_size': len(test_data),
        'skipped': skipped,
        'source_distribution': source_counts,
        'seed': args.seed
    }
    
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"\n✅ Metadata saved to: {metadata_path}")
    
    # Show examples
    print("\n" + "=" * 80)
    print("Example from Training Set")
    print("=" * 80)
    example = train_data[0]
    print(f"\nSource: {example['source']}")
    print(f"\nPrompt:\n{example['prompt'][:200]}...")
    print(f"\nSolution:\n{example['solution'][:200]}...")
    print(f"\nGround Truth Answer: {example['answer']}")
    
    print("\n" + "=" * 80)
    print("✅ Data Preparation Complete!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Review the processed data in:", output_dir)
    print("2. Run GRPO training: bash scripts/train_grpo.sh")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare NuminaMath-CoT data")
    parser.add_argument("--output_dir", type=str, default="./data/processed",
                       help="Output directory for processed data")
    parser.add_argument("--train_size", type=int, default=None,
                       help="Number of training samples (None = use all)")
    parser.add_argument("--val_size", type=int, default=1000,
                       help="Number of validation samples")
    parser.add_argument("--test_size", type=int, default=1000,
                       help="Number of test samples")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    args = parser.parse_args()
    prepare_data(args)
