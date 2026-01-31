# Quick Start Guide - RTX 4000 Ada

## 🚀 Get Training in 5 Minutes

**Your GPU:** NVIDIA RTX 4000 Ada (20GB VRAM) ✅  
**Status:** Everything pre-configured for your hardware!

---

## ⚡ 3-Step Setup

### 1️⃣ Install (2 minutes)
```bash
cd grpo-math-trainer
pip install -r requirements.txt

# CRITICAL: Flash Attention for 2-3x speedup
pip install flash-attn --no-build-isolation
```

### 2️⃣ Get Data (5 minutes)
```bash
# Download 860k math problems
python data/download_data.py

# Start with 10k samples (RECOMMENDED)
python data/prepare_data.py --train_size 10000
```

### 3️⃣ Train! (8-12 hours)
```bash
export CUDA_VISIBLE_DEVICES=0
bash scripts/train_grpo.sh
```

**Done!** Monitor progress at wandb.ai

---

## 📊 What to Expect

| Metric | Value |
|--------|-------|
| **Memory Usage** | ~19GB / 20GB |
| **Speed** | 8-12 steps/minute |
| **Time (10k)** | 8-12 hours |
| **Time (860k)** | 4-5 days |
| **Improvement** | +5-6% on MATH |

---

## ✅ Already Configured

Everything is set for RTX 4000 Ada:

```
✅ LoRA enabled (REQUIRED)
✅ Flash Attention (2-3x faster)
✅ 32 samples/prompt (NOT 64)
✅ Gradient checkpointing
✅ bfloat16 precision
✅ 1024 max tokens
```

**No changes needed!**

---

## ⚠️ Troubleshooting

### Out of Memory?
Edit `config/grpo_config.yaml`:
```yaml
num_samples_per_prompt: 24  # Reduce from 32
```

### Too Slow?
```bash
# Verify Flash Attention
python -c "import flash_attn; print('OK')"
```

### Not Learning?
```bash
# Check wandb for reward increasing
# Should go from 0.1 → 0.4+
```

---

## 📚 More Info

- **RTX_4000_ADA_SETUP.md** - Complete setup guide
- **README_GITHUB.md** - Project overview  
- **FILE_EXPLANATIONS.md** - Deep dive

---

**Ready!** Run `bash scripts/train_grpo.sh` 🚀
