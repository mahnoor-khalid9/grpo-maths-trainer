# GRPO Mathematical Reasoning Training Project

This project implements Group Relative Policy Optimization (GRPO) for training language models on mathematical reasoning using the NuminaMath-CoT dataset.

## 📋 Overview

**What is GRPO?**
Group Relative Policy Optimization is a memory-efficient reinforcement learning algorithm that improves upon PPO by eliminating the need for a critic/value model. It estimates advantages by comparing rewards within a group of samples generated for the same prompt.

**Why This Project?**
- Train models specifically for mathematical reasoning
- Use 860k high-quality math problems from NuminaMath-CoT
- Memory-efficient training (50% less GPU memory than PPO)
- State-of-the-art results on MATH, GSM8K benchmarks

## 🎯 Recommended Base Models

Based on research and benchmarks, here are the best models to use:

### **Best Choice: Qwen2.5-Math-7B-Base**
- **Why**: Specifically pre-trained on mathematical content
- **Performance**: Best in-domain performance
- **Hub**: `Qwen/Qwen2.5-Math-7B-Base`

### Alternative Options:
1. **DeepSeek-Math-7B-Base** - Used in original GRPO paper
2. **Qwen2.5-7B-Base** - Good general model
3. **Qwen2.5-Math-1.5B-Base** - For resource-constrained setups

## 📊 Dataset: NuminaMath-CoT

- **Total Samples**: 859,608 training + 100 test
- **Sources**: 
  - cn_k12 (276k) - Chinese K-12 problems
  - synthetic_math (168k) - AI-generated problems  
  - olympiads (151k) - Competition problems
  - orca_math (153k) - Chain-of-thought problems
  - Others: aops_forum, amc_aime, gsm8k, math, synthetic_amc

- **Format**: Each sample contains:
  - `problem`: The mathematical question
  - `solution`: Step-by-step reasoning with final answer in \\boxed{}
  - `messages`: Formatted as user/assistant conversation

## 🏗️ Project Structure

```
grpo_math_project/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config/
│   ├── model_config.yaml    # Model and training hyperparameters
│   └── grpo_config.yaml     # GRPO-specific settings
├── data/
│   ├── download_data.py     # Download NuminaMath-CoT dataset
│   ├── prepare_data.py      # Preprocess and format data
│   └── reward_function.py   # Math verification reward
├── scripts/
│   ├── train_grpo.sh        # Main training script
│   ├── run_sft.sh          # Supervised fine-tuning (optional)
│   └── evaluate.sh          # Evaluation script
├── src/
│   ├── grpo_trainer.py      # GRPO training implementation
│   ├── model_loader.py      # Load and setup models
│   └── data_loader.py       # Data loading utilities
├── utils/
│   ├── math_verify.py       # Verify mathematical answers
│   ├── logging_utils.py     # Logging and monitoring
│   └── checkpoint_utils.py  # Save/load checkpoints
└── evaluation/
    ├── eval_math.py         # Evaluate on MATH benchmark
    └── eval_gsm8k.py        # Evaluate on GSM8K benchmark
```

## 🚀 Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
```bash
python data/download_data.py
```

### 3. Prepare Data
```bash
python data/prepare_data.py
```

### 4. Optional: Supervised Fine-Tuning First
```bash
bash scripts/run_sft.sh
```

### 5. Run GRPO Training
```bash
bash scripts/train_grpo.sh
```

### 6. Evaluate
```bash
bash scripts/evaluate.sh
```

## ⚙️ Hardware Requirements

### Minimum (with 7B model):
- **GPU**: 1x A100 (80GB) or 2x A100 (40GB)
- **RAM**: 64GB
- **Storage**: 500GB

### Recommended (for faster training):
- **GPU**: 4x A100 (80GB)
- **RAM**: 256GB
- **Storage**: 1TB

### With Optimizations (LoRA + Gradient Checkpointing):
- **GPU**: 1x RTX 4090 (24GB) possible with 1.5B model
- **RAM**: 32GB
- **Storage**: 200GB

## 🎓 How GRPO Works

### Traditional PPO:
1. Generate responses
2. Score with reward model
3. Train **value network** to estimate future rewards
4. Update policy using value estimates
5. **Requires**: Policy, Reference, Critic, Reward models (4 models)

### GRPO Innovation:
1. Generate **multiple** responses per prompt (e.g., 64 samples)
2. Score each response
3. **Estimate advantage from group statistics**:
   - Mean reward of group = baseline
   - Advantage = (individual reward - mean) / std
4. Update policy using group-relative advantages
5. **Requires**: Policy, Reference, Reward models (3 models)

### Key Benefit:
- **50% less memory**: No critic model needed
- **Simpler**: Fewer hyperparameters to tune
- **Effective**: Same or better performance than PPO

## 📈 Expected Results

Based on DeepSeekMath paper using GRPO on math data:

| Model | GSM8K | MATH | Training Time |
|-------|-------|------|---------------|
| Base (no RL) | 64.1% | 34.2% | - |
| After SFT | 82.9% | 46.8% | ~24h (4xA100) |
| After GRPO | 88.2% | 51.7% | ~48h (4xA100) |

**Improvements from GRPO**:
- GSM8K: +5.3%
- MATH: +4.9%
- Generalizes to out-of-domain tasks!

## 🔧 Hyperparameters (Recommended)

### Training:
- **Learning Rate**: 1e-6 (policy), 2e-5 (SFT)
- **Batch Size**: 1024 (with gradient accumulation)
- **Samples per Prompt**: 64
- **Max Length**: 2048 tokens
- **KL Coefficient**: 0.04
- **Training Steps**: ~10,000

### Data:
- **Training Samples**: Start with 10k, scale to full 860k
- **Validation**: 1000 samples
- **Test**: Use MATH-500, GSM8K, AIME benchmarks

## 📝 Key Files Explained

### `grpo_trainer.py`
Implements the core GRPO algorithm:
- Group sampling (64 responses per question)
- Reward computation (math verification)
- Advantage estimation from group statistics
- Policy updates with KL divergence constraint

### `reward_function.py`
Verifies mathematical correctness:
- Extract answer from \\boxed{} format
- Compare with ground truth
- Symbolic math equivalence checking
- Returns 1.0 (correct) or 0.0 (incorrect)

### `math_verify.py`
Advanced verification using sympy:
- Normalize mathematical expressions
- Handle fractions, decimals, equations
- Equivalent expression checking

## 🎯 Training Tips

1. **Start Small**: Begin with 10k samples to validate pipeline
2. **Monitor KL Divergence**: Keep it below 0.1 to prevent mode collapse
3. **Check Advantage Distribution**: Should center around 0
4. **Use Validation**: Monitor MATH-500 performance every 500 steps
5. **Length Control**: Penalize very long solutions to prevent rambling
6. **Checkpointing**: Save every 1000 steps

## 🐛 Troubleshooting

### Out of Memory:
- Reduce batch size
- Reduce samples per prompt (64 → 32)
- Enable gradient checkpointing
- Use LoRA instead of full fine-tuning

### Poor Performance:
- Check reward function is working correctly
- Ensure answers are properly extracted
- Verify data preprocessing
- Try longer training (more steps)

### Mode Collapse (KL explodes):
- Decrease learning rate
- Increase KL coefficient
- Reduce number of training steps per rollout

## 📚 References

1. **GRPO Paper**: DeepSeekMath (arXiv:2402.03300)
2. **Dataset**: NuminaMath-CoT (Hugging Face)
3. **Benchmarks**: MATH (Hendrycks et al.), GSM8K (Cobbe et al.)
4. **LUFFY**: Learning to Reason under Off-Policy Guidance

## 📧 Support

For issues or questions:
- Check troubleshooting section
- Review configuration files
- Ensure all dependencies are installed
- Verify GPU compatibility

## 📄 License

This project follows the licenses of:
- Base models (check model card)
- NuminaMath-CoT dataset (Apache 2.0)
- Dependencies (various open-source licenses)

---

**Good luck with your mathematical reasoning model training! 🚀**
