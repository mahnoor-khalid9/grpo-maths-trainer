# Complete File-by-File Explanation

This document explains every file in the GRPO Math Project in detail.

## 📁 Project Structure Overview

```
grpo_math_project/
├── README.md                    # Main project documentation
├── requirements.txt             # Python dependencies
├── FILE_EXPLANATIONS.md         # This file
├── config/
│   ├── model_config.yaml       # Model and training settings
│   └── grpo_config.yaml        # GRPO algorithm settings
├── data/
│   ├── download_data.py        # Downloads NuminaMath-CoT dataset
│   ├── prepare_data.py         # Preprocesses and formats data
│   └── reward_function.py      # Mathematical verification
├── scripts/
│   ├── train_grpo.sh          # Main training launcher
│   ├── run_sft.sh             # Supervised fine-tuning (optional)
│   └── evaluate.sh             # Evaluation script
├── src/
│   ├── grpo_trainer.py        # Core GRPO implementation
│   ├── model_loader.py         # Model loading utilities
│   └── data_loader.py          # Data loading utilities
├── utils/
│   ├── math_verify.py          # Answer verification
│   ├── logging_utils.py        # Logging and monitoring
│   └── checkpoint_utils.py     # Checkpoint management
└── evaluation/
    ├── eval_math.py            # MATH benchmark evaluation
    └── eval_gsm8k.py           # GSM8K benchmark evaluation
```

---

## 📄 Core Files Explained

### 1. README.md
**Purpose**: Main project documentation and getting started guide

**What it contains**:
- Project overview and motivation
- Dataset information
- Recommended base models
- Installation instructions
- Quick start guide
- Hardware requirements
- GRPO algorithm explanation
- Expected results
- Troubleshooting

**Why it's important**: This is the first file anyone should read. It provides complete context for the project and answers most common questions.

---

### 2. requirements.txt
**Purpose**: Lists all Python package dependencies

**Key dependencies explained**:

```python
# Core Deep Learning
torch>=2.1.0          # PyTorch: neural network framework
transformers>=4.36.0  # Hugging Face: model loading and utilities
accelerate>=0.25.0    # Distributed training acceleration
peft>=0.7.0          # LoRA: memory-efficient fine-tuning

# Training & RL
trl>=0.7.10          # Transformers Reinforcement Learning library
                     # Contains GRPO implementation
datasets>=2.16.0     # Data loading and processing
deepspeed>=0.12.0    # Multi-GPU training optimization

# Math Verification
sympy>=1.12          # Symbolic mathematics for answer checking
numpy>=1.24.0        # Numerical computations
scipy>=1.11.0        # Scientific computing

# Utilities
wandb>=0.16.0        # Experiment tracking and visualization
tensorboard>=2.15.0  # Alternative logging
pyyaml>=6.0          # Configuration file parsing
tqdm>=4.66.0         # Progress bars

# Optional but recommended
flash-attn>=2.5.0    # Fast attention (2-3x speedup)
bitsandbytes>=0.41.0 # 8-bit optimizers (memory savings)
```

**Installation**:
```bash
pip install -r requirements.txt
```

---

### 3. config/model_config.yaml
**Purpose**: Configure model and training hyperparameters

**Structure explained**:

```yaml
model:
  name: "Qwen/Qwen2.5-Math-7B-Base"
  # This is the recommended base model
  # Why? Pre-trained specifically on mathematical content
  # Alternatives:
  # - Qwen/Qwen2.5-Math-1.5B-Base (smaller, faster)
  # - deepseek-ai/deepseek-math-7b-base (original GRPO paper)
  
  torch_dtype: "bfloat16"
  # Use bfloat16 on A100, float16 on older GPUs
  # bfloat16 has better training stability
  
  device_map: "auto"
  # Automatically distributes model across available GPUs
  
  use_flash_attention: true
  # 2-3x faster training, requires flash-attn package
  # Only works on Ampere+ GPUs (A100, H100, RTX 30/40 series)
  
  gradient_checkpointing: true
  # Trades compute for memory (40-50% memory reduction)
  # Slows training by ~20% but enables larger batch sizes
  
  use_lora: false
  # Set to true to enable LoRA (Low-Rank Adaptation)
  # Use LoRA if you have <40GB VRAM
  
  lora_config:
    r: 64  # Rank of LoRA matrices (higher = more capacity)
    lora_alpha: 16  # Scaling factor
    # Only these layers will be trained:
    target_modules: ["q_proj", "v_proj", "k_proj", "o_proj"]

training:
  output_dir: "./outputs/grpo_qwen_math"
  # Where to save checkpoints
  
  per_device_train_batch_size: 1
  # Batch size per GPU
  # Keep at 1 for GRPO (we generate multiple samples per question)
  
  gradient_accumulation_steps: 32
  # Effective batch = batch_size * grad_accum * num_gpus
  # Example: 1 * 32 * 4 = 128 effective batch size
  
  learning_rate: 1.0e-6
  # Very important! Use low LR for RL fine-tuning
  # Too high → instability, too low → no learning
  # 1e-6 is proven to work well for GRPO
  
  max_length: 2048
  # Maximum sequence length
  # Longer = more memory but can handle complex proofs
```

**Why these values?**
- Based on DeepSeekMath paper (arXiv:2402.03300)
- Proven to work on MATH/GSM8K benchmarks
- Balances performance and resource usage

---

### 4. config/grpo_config.yaml
**Purpose**: GRPO-specific algorithm parameters

**Key parameters explained**:

```yaml
grpo:
  num_samples_per_prompt: 64
  # This is the "group" in Group Relative Policy Optimization
  # We generate 64 different solutions for each math problem
  # Why 64? Balances statistical reliability with compute cost
  # Minimum recommended: 16
  # More samples = better advantage estimation
  
  kl_coef: 0.04
  # KL divergence penalty coefficient
  # Prevents the model from deviating too far from reference
  # Too high (>0.1): model barely learns
  # Too low (<0.01): model forgets previous knowledge
  # 0.04 is the sweet spot from DeepSeekMath
  
  temperature: 0.7
  # Sampling temperature during generation
  # Must be > 0 for diverse completions
  # 0.7 balances diversity with reasonableness
  
  cliprange: 0.2
  # PPO-style clipping to prevent large policy updates
  # Ensures training stability
  
  reward_type: "binary"
  # Options:
  # - binary: 1.0 for correct, 0.0 for incorrect
  # - length_normalized: penalize very long solutions
  # - cosine_schedule: from LUFFY paper
  
  use_baseline_subtraction: true
  # Subtract mean reward of group (core GRPO idea)
  
  use_std_normalization: true
  # Divide by standard deviation (normalizes advantages)

verification:
  method: "symbolic"
  # How to verify mathematical correctness
  # Options:
  # - symbolic: use sympy for exact matching
  # - regex: pattern matching (fast but less accurate)
  # - llm_judge: use another model (expensive)
  
  extract_boxed: true
  # Look for answer in \\boxed{} format
  # Standard in mathematical reasoning datasets
```

**Critical parameters**:
1. `num_samples_per_prompt`: Directly affects GPU memory and training time
2. `kl_coef`: Most important for training stability
3. `temperature`: Must be >0 for GRPO to work

---

### 5. data/download_data.py
**Purpose**: Download NuminaMath-CoT dataset from Hugging Face

**What it does**:
1. Connects to Hugging Face Hub
2. Downloads ~860k mathematical problems
3. Saves to `./data/raw/`
4. Shows dataset statistics
5. Provides data source breakdown

**Usage**:
```bash
python data/download_data.py
```

**Output**:
- `./data/raw/numina_math_cot.jsonl` (~4GB)
- `./data/raw/metadata.json` (dataset info)

**How it works**:
```python
# Uses Hugging Face datasets library
dataset = load_dataset(
    "AI-MO/NuminaMath-CoT",
    split="train",
    trust_remote_code=True
)

# Iterates through and saves to JSONL
for example in dataset:
    f.write(json.dumps(example) + '\n')
```

**Why JSONL?**
- Easy to stream (don't need to load all in memory)
- Each line is a complete JSON object
- Standard format for NLP datasets

---

### 6. data/prepare_data.py
**Purpose**: Preprocess and format data for training

**What it does**:
1. Loads raw JSONL data
2. Formats each example:
   - Extract question (prompt)
   - Extract solution
   - Extract ground truth answer from \\boxed{}
   - Format as conversation (user/assistant)
3. Creates train/val/test splits
4. Saves in training-ready format

**Key function - extract_boxed_answer**:
```python
def extract_boxed_answer(solution: str) -> str:
    # Find \\boxed{42} in solution text
    pattern = r'\\boxed\{([^}]+)\}'
    matches = re.findall(pattern, solution)
    
    if matches:
        return matches[-1].strip()  # Last boxed = final answer
    return ""
```

**Why this matters**:
- GRPO needs ground truth answers to compute rewards
- Must extract from LaTeX format
- Need to handle edge cases (multiple boxes, no boxes, etc.)

**Output format**:
```json
{
  "prompt": "Solve: 2x + 3 = 7",
  "solution": "Step 1: Subtract 3...\n\\boxed{2}",
  "answer": "2",
  "source": "synthetic_math",
  "messages": [
    {"role": "user", "content": "Solve: 2x + 3 = 7"},
    {"role": "assistant", "content": "Step 1: ...\\boxed{2}"}
  ]
}
```

---

### 7. data/reward_function.py
**Purpose**: Verify mathematical correctness and compute rewards

**Core class - MathRewardFunction**:

```python
class MathRewardFunction:
    def compute_reward(self, completion, ground_truth):
        # Step 1: Extract predicted answer
        predicted = self.extract_boxed_answer(completion)
        
        # Step 2: Check equivalence
        is_correct = self.check_equivalence(predicted, ground_truth)
        
        # Step 3: Return reward
        return 1.0 if is_correct else 0.0
```

**Why it's critical**:
- This is what the RL algorithm optimizes for
- Wrong reward function → wrong behavior
- Must handle mathematical equivalence, not just string matching

**Equivalence checking**:
```python
def check_equivalence(self, predicted, ground_truth):
    # Try multiple methods:
    
    # 1. Direct string match (after normalization)
    if normalize(predicted) == normalize(ground_truth):
        return True
    
    # 2. Symbolic math (using sympy)
    if simplify(predicted - ground_truth) == 0:
        return True
    
    # 3. Numerical comparison (for floats)
    if abs(float(predicted) - float(ground_truth)) < 1e-6:
        return True
    
    return False
```

**Why multiple methods?**
- "1/2" should equal "0.5"
- "\\frac{1}{2}" should equal "0.5"
- "x^2 - x^2" should equal "0"
- Need robust checking for all formats

---

### 8. src/grpo_trainer.py
**Purpose**: Core GRPO training implementation

**Main class - GRPOTrainer**:

This is the heart of the project. Let me explain the key methods:

#### `__init__`: Initialize trainer
```python
def __init__(self, model_name, config, reward_fn):
    # Load policy model (the one we train)
    self.policy_model = load_model(model_name)
    
    # Load reference model (frozen copy)
    self.ref_model = load_model(model_name)
    self.ref_model.eval()  # Never trains
    
    # Setup optimizer
    self.optimizer = AdamW(...)
```

**Why two models?**
- Policy model: gets updated during training
- Reference model: stays frozen
- KL divergence prevents policy from straying too far from reference
- This prevents "mode collapse" (forgetting everything it knew)

#### `generate_completions`: Generate multiple solutions
```python
def generate_completions(self, prompts, num_samples=64):
    # For each prompt, generate N different solutions
    for _ in range(num_samples):
        outputs = self.policy_model.generate(
            prompts,
            temperature=0.7,  # Randomness
            top_p=0.9,  # Nucleus sampling
            do_sample=True  # Must be True!
        )
        completions.append(outputs)
    
    return completions  # Returns 64 solutions per prompt
```

**Why generate multiple solutions?**
- This is what makes GRPO different from PPO!
- We need a "group" to estimate the baseline
- More samples = better baseline estimate
- But more samples = more compute

#### `compute_advantages`: The GRPO magic!
```python
def compute_advantages(self, rewards):
    advantages = []
    
    for group_rewards in rewards:
        # Group statistics (THIS IS THE KEY INNOVATION)
        mean = np.mean(group_rewards)  # Baseline from group!
        std = np.std(group_rewards)
        
        # Normalize each reward
        group_advantages = [
            (reward - mean) / std
            for reward in group_rewards
        ]
        
        advantages.append(group_advantages)
    
    return advantages
```

**What's happening here?**
1. We have 64 solutions for one problem
2. Some got reward 1.0 (correct), some got 0.0 (wrong)
3. Mean might be 0.25 (16 correct out of 64)
4. Correct solutions get advantage (1.0 - 0.25) / std = positive
5. Wrong solutions get advantage (0.0 - 0.25) / std = negative
6. Policy learns to increase probability of positive advantage actions

**Why this works without a value function?**
- Traditional PPO needs V(s) to estimate: "how good is this state?"
- GRPO uses group statistics: "how good is this action relative to others?"
- Mathematically equivalent for our case!
- Saves 50% memory (no critic model)

#### `compute_loss`: Policy optimization
```python
def compute_loss(self, log_probs, old_log_probs, ref_log_probs, advantages):
    # PPO-style clipped objective
    ratio = torch.exp(log_probs - old_log_probs)
    clipped_ratio = torch.clamp(ratio, 1 - 0.2, 1 + 0.2)
    
    policy_loss = -advantages * min(ratio, clipped_ratio)
    
    # KL divergence penalty
    kl_penalty = kl_coef * (log_probs - ref_log_probs)
    
    total_loss = policy_loss + kl_penalty
    return total_loss
```

**Why clipping?**
- Prevents making policy updates that are too large
- Ensures training stability
- Standard in PPO/GRPO

**Why KL penalty?**
- Keeps policy close to reference model
- Prevents catastrophic forgetting
- Higher kl_coef = more conservative updates

---

### 9. scripts/train_grpo.sh
**Purpose**: Bash script to launch training

**What it does**:
1. Sets up environment variables
2. Checks that data and config exist
3. Launches training with correct flags
4. Handles both single-GPU and multi-GPU
5. Logs output to file

**Single GPU**:
```bash
python src/grpo_trainer.py \
    --config config/model_config.yaml \
    --train_file data/processed/train.jsonl
```

**Multi-GPU (recommended)**:
```bash
torchrun --nproc_per_node=4 \
    src/grpo_trainer.py \
    --config config/model_config.yaml
```

**Why torchrun?**
- Handles distributed training automatically
- Spawns one process per GPU
- Synchronizes gradients across GPUs
- More efficient than DataParallel

---

## 🎯 How It All Fits Together

### Training Pipeline Flow:

```
1. Download Data (download_data.py)
   ↓
   860k math problems in ./data/raw/

2. Prepare Data (prepare_data.py)
   ↓
   Formatted with prompts, solutions, answers in ./data/processed/

3. Load Configuration (config/*.yaml)
   ↓
   Model settings, GRPO parameters

4. Initialize Trainer (grpo_trainer.py)
   ↓
   Load policy model, reference model, optimizer

5. Training Loop:
   For each batch of prompts:
   
   a) Generate Completions
      - Generate 64 solutions per problem
      - Sample with temperature=0.7
   
   b) Compute Rewards
      - Extract answers with reward_function.py
      - Compare to ground truth
      - Assign 1.0 or 0.0
   
   c) Compute Advantages
      - mean_reward = average of 64 rewards
      - advantage = (reward - mean) / std
      - This is the GRPO innovation!
   
   d) Update Policy
      - Compute policy loss with advantages
      - Add KL penalty (stay close to reference)
      - Backpropagate and update weights
   
   e) Log Metrics
      - Reward, advantage, KL divergence
      - Send to wandb/tensorboard

6. Evaluate
   - Test on MATH-500, GSM8K benchmarks
   - Compare with baseline

7. Save Checkpoint
   - Save every 500 steps
   - Keep final model
```

---

## 📊 Understanding GRPO Visually

### What happens in one training step:

```
Problem: "What is 2 + 2?"

┌─────────────────────────────────────┐
│ Generate 64 Completions             │
├─────────────────────────────────────┤
│ 1. "2 + 2 = \\boxed{4}"  → reward 1.0 │
│ 2. "2 + 2 = \\boxed{5}"  → reward 0.0 │
│ 3. "2 + 2 = \\boxed{4}"  → reward 1.0 │
│ ...                                 │
│ 64. "2 + 2 = \\boxed{22}" → reward 0.0 │
└─────────────────────────────────────┘
         ↓
┌─────────────────────────────────────┐
│ Compute Group Statistics            │
├─────────────────────────────────────┤
│ Mean reward = 0.40 (25/64 correct)  │
│ Std reward = 0.49                   │
└─────────────────────────────────────┘
         ↓
┌─────────────────────────────────────┐
│ Compute Advantages                  │
├─────────────────────────────────────┤
│ Correct (1.0): adv = (1.0-0.4)/0.49 = +1.22 │
│ Wrong (0.0): adv = (0.0-0.4)/0.49 = -0.82   │
└─────────────────────────────────────┘
         ↓
┌─────────────────────────────────────┐
│ Update Policy                       │
├─────────────────────────────────────┤
│ Increase prob of: "\\boxed{4}"      │
│ Decrease prob of: "\\boxed{5}", etc │
└─────────────────────────────────────┘
```

---

## 🎓 Key Concepts Explained

### 1. Why GRPO instead of PPO?

**PPO requires**:
- Policy network (7B parameters)
- Value network (7B parameters)
- Reference network (7B parameters)
- Reward model (7B parameters)
- **Total: 28B parameters in memory!**

**GRPO requires**:
- Policy network (7B parameters)
- Reference network (7B parameters)
- Reward function (code, not a model!)
- **Total: 14B parameters in memory!**

**Result**: 50% memory savings, same or better performance!

### 2. Why generate 64 samples?

**Statistical reliability**:
- Few samples (e.g., 4) → noisy baseline estimate
- Many samples (e.g., 64) → reliable baseline
- But more samples = more GPU compute

**Sweet spot**: 32-64 samples
- DeepSeekMath used 64
- LUFFY paper used 64
- Minimum recommended: 16

### 3. What is KL divergence penalty?

**Intuition**:
- Reference model knows a lot (math, coding, language)
- We want to improve math without forgetting other skills
- KL penalty = "stay close to what you knew before"

**Math**:
```
KL(policy || reference) = E[log policy(x) - log reference(x)]
```

If KL is large → policy has diverged too much

### 4. How does temperature affect training?

**Temperature = 0.0**: Always pick most likely token
- No diversity
- All 64 completions might be identical!
- GRPO doesn't work

**Temperature = 0.7**: Balanced randomness
- Diverse completions
- Still reasonable outputs
- GRPO works well

**Temperature = 2.0**: Very random
- Too much noise
- Many nonsense outputs
- Unstable training

---

## 💡 Tips for Success

### 1. Start Small
```bash
# Don't train on full 860k right away!
python data/prepare_data.py --train_size 10000
```

Why?
- Validate pipeline quickly
- Find bugs early
- Iterate faster

### 2. Monitor These Metrics

**Good training looks like**:
- Reward: steadily increasing (0.1 → 0.4 → 0.6)
- KL divergence: stays below 0.1
- Advantage mean: stays around 0
- Advantage std: stays around 1

**Bad training looks like**:
- Reward: stuck at 0.0 (broken reward function?)
- KL divergence: exploding (learning rate too high!)
- Advantage mean: far from 0 (imbalanced rewards?)

### 3. Debugging Checklist

**Model generates garbage?**
- [ ] Check temperature > 0
- [ ] Check tokenizer has correct special tokens
- [ ] Check max_new_tokens is sufficient

**Reward always 0.0?**
- [ ] Check answer extraction working
- [ ] Check ground truth format correct
- [ ] Test reward function on simple examples

**Out of memory?**
- [ ] Reduce num_samples_per_prompt (64 → 32)
- [ ] Enable gradient checkpointing
- [ ] Use LoRA instead of full fine-tuning
- [ ] Reduce max_length (2048 → 1024)

---

## 🚀 Next Steps After Training

### 1. Evaluate on Benchmarks
```bash
python evaluation/eval_math.py --model ./outputs/grpo_qwen_math/final
python evaluation/eval_gsm8k.py --model ./outputs/grpo_qwen_math/final
```

### 2. Compare with Baseline
- Test base model on same benchmarks
- Calculate improvement
- Analyze where model improved most

### 3. Error Analysis
- Collect problems model got wrong
- Categorize errors:
  - Calculation mistakes?
  - Logic errors?
  - Missing steps?
- Use insights to improve training

### 4. Iterate
- Try different hyperparameters
- Add more training data
- Experiment with reward shaping

---

## 📚 Further Reading

- **DeepSeekMath Paper**: arXiv:2402.03300
  - Original GRPO paper
  - Detailed algorithmic description
  
- **LUFFY Paper**: arXiv:2504.14945
  - Off-policy learning for math
  - Advanced reward shaping

- **PPO Paper**: arXiv:1707.06347
  - Understanding the base algorithm
  - Why clipping matters

---

This completes the comprehensive file-by-file explanation. Each file serves a specific purpose in the training pipeline, from data preparation to model optimization.
