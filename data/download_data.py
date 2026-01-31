"""
Download NuminaMath-CoT Dataset

This script downloads the NuminaMath-CoT dataset from Hugging Face Hub.
The dataset contains 860k mathematical reasoning problems with chain-of-thought solutions.

Usage:
    python data/download_data.py

The script will:
1. Download the dataset from Hugging Face
2. Save it to ./data/raw/
3. Display dataset statistics
"""

import os
from datasets import load_dataset
from pathlib import Path
import json


def download_numina_math():
    """Download NuminaMath-CoT dataset from Hugging Face"""
    
    print("=" * 80)
    print("Downloading NuminaMath-CoT Dataset")
    print("=" * 80)
    
    # Create data directory
    data_dir = Path("./data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n📥 Downloading dataset from Hugging Face...")
    print("Dataset: AI-MO/NuminaMath-CoT")
    print("This may take a few minutes depending on your internet connection.\n")
    
    try:
        # Load dataset
        dataset = load_dataset(
            "AI-MO/NuminaMath-CoT",
            split="train",  # Main training split
            trust_remote_code=True
        )
        
        print(f"✅ Downloaded {len(dataset)} samples")
        
        # Also load test split if available
        try:
            test_dataset = load_dataset(
                "AI-MO/NuminaMath-CoT",
                split="test",
                trust_remote_code=True
            )
            print(f"✅ Downloaded {len(test_dataset)} test samples")
        except:
            print("⚠️  No test split available, will create validation split from training data")
            test_dataset = None
        
        # Display dataset info
        print("\n" + "=" * 80)
        print("Dataset Information")
        print("=" * 80)
        print(f"\nTotal training samples: {len(dataset):,}")
        if test_dataset:
            print(f"Total test samples: {len(test_dataset):,}")
        
        # Show column names
        print(f"\nColumns: {dataset.column_names}")
        
        # Analyze data sources
        print("\n📊 Data Source Distribution:")
        print("-" * 40)
        source_counts = {}
        for example in dataset:
            source = example.get('source', 'unknown')
            source_counts[source] = source_counts.get(source, 0) + 1
        
        # Sort by count
        for source, count in sorted(source_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(dataset)) * 100
            print(f"{source:20s}: {count:8,} ({percentage:5.2f}%)")
        
        # Show example
        print("\n" + "=" * 80)
        print("Example Problem")
        print("=" * 80)
        example = dataset[0]
        print(f"\nSource: {example.get('source', 'N/A')}")
        print(f"\nProblem:\n{example['problem'][:300]}...")
        print(f"\nSolution:\n{example['solution'][:300]}...")
        
        # Save to disk
        print("\n💾 Saving dataset to disk...")
        save_path = data_dir / "numina_math_cot.jsonl"
        
        with open(save_path, 'w', encoding='utf-8') as f:
            for example in dataset:
                f.write(json.dumps(example, ensure_ascii=False) + '\n')
        
        print(f"✅ Saved to: {save_path}")
        print(f"   File size: {save_path.stat().st_size / (1024**3):.2f} GB")
        
        if test_dataset:
            test_save_path = data_dir / "numina_math_cot_test.jsonl"
            with open(test_save_path, 'w', encoding='utf-8') as f:
                for example in test_dataset:
                    f.write(json.dumps(example, ensure_ascii=False) + '\n')
            print(f"✅ Test set saved to: {test_save_path}")
        
        # Save metadata
        metadata = {
            'dataset_name': 'NuminaMath-CoT',
            'source': 'AI-MO/NuminaMath-CoT',
            'total_samples': len(dataset),
            'test_samples': len(test_dataset) if test_dataset else 0,
            'source_distribution': source_counts,
            'columns': dataset.column_names,
        }
        
        metadata_path = data_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dumps(metadata, f, indent=2)
        print(f"✅ Metadata saved to: {metadata_path}")
        
        print("\n" + "=" * 80)
        print("✅ Download Complete!")
        print("=" * 80)
        print("\nNext steps:")
        print("1. Run: python data/prepare_data.py")
        print("2. This will preprocess and format the data for training")
        
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {e}")
        print("\nTroubleshooting:")
        print("1. Check your internet connection")
        print("2. Ensure you have enough disk space (~5GB)")
        print("3. Try: pip install --upgrade datasets")
        print("4. Check Hugging Face status: https://status.huggingface.co")
        raise


if __name__ == "__main__":
    download_numina_math()
