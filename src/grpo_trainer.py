"""
GRPO (Group Relative Policy Optimization) Trainer

This module implements the GRPO algorithm for training language models with RL.

GRPO Overview:
--------------
1. For each prompt, generate N completions (the "group")
2. Score each completion with reward function
3. Estimate advantage using group statistics:
   - Baseline = mean reward of group
   - Advantage = (reward - baseline) / std(rewards)
4. Update policy using PPO-style objective with KL penalty
5. No critic model needed!

Key differences from PPO:
- No value/critic model (saves 50% memory)
- Advantage estimated from group, not value function
- Requires larger batch sizes (more samples per prompt)

This implementation is based on:
- DeepSeekMath paper (arXiv:2402.03300)
- TRL library structure
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_scheduler
)
from trl import AutoModelForCausalLMWithValueHead
from peft import get_peft_model, LoraConfig
import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm
import wandb
import os
import yaml

# Local imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data.reward_function import MathRewardFunction


class GRPOTrainer:
    """
    GRPO Trainer for Mathematical Reasoning
    
    This class implements the complete GRPO training loop.
    """
    
    def __init__(
        self,
        model_name: str,
        config: Dict,
        reward_fn: MathRewardFunction,
        output_dir: str = "./outputs",
        use_wandb: bool = True
    ):
        """
        Initialize GRPO Trainer
        
        Args:
            model_name: Name or path of base model
            config: Training configuration dictionary
            reward_fn: Reward function for scoring completions
            output_dir: Directory to save checkpoints
            use_wandb: Whether to use Weights & Biases logging
        """
        self.config = config
        self.reward_fn = reward_fn
        self.output_dir = output_dir
        self.use_wandb = use_wandb
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize wandb
        if use_wandb:
            wandb.init(
                project=config.get('wandb', {}).get('project', 'grpo-math'),
                name=config.get('wandb', {}).get('name', 'grpo-training'),
                config=config
            )
        
        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load models
        print("Loading policy model...")
        self.policy_model = self._load_model(model_name, config['model'])
        
        print("Loading reference model...")
        self.ref_model = self._load_model(model_name, config['model'])
        self.ref_model.eval()  # Reference model stays frozen
        for param in self.ref_model.parameters():
            param.requires_grad = False
        
        # GRPO configuration
        self.grpo_config = config['grpo']
        self.num_samples = self.grpo_config['num_samples_per_prompt']
        self.kl_coef = self.grpo_config['kl_coef']
        self.cliprange = self.grpo_config['cliprange']
        
        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            self.policy_model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Setup learning rate scheduler
        self.scheduler = get_scheduler(
            config['training']['lr_scheduler_type'],
            optimizer=self.optimizer,
            num_warmup_steps=config['training']['warmup_steps'],
            num_training_steps=config['training']['max_steps']
        )
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
    
    def _load_model(self, model_name: str, config: Dict):
        """Load model with configuration"""
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=getattr(torch, config['torch_dtype']),
            device_map=config['device_map'],
            trust_remote_code=config['trust_remote_code']
        )
        
        # Apply LoRA if enabled
        if config.get('use_lora', False):
            lora_config = LoraConfig(**config['lora_config'])
            model = get_peft_model(model, lora_config)
            print(f"✅ Applied LoRA: {model.print_trainable_parameters()}")
        
        # Enable gradient checkpointing if specified
        if config.get('gradient_checkpointing', False):
            model.gradient_checkpointing_enable()
            print("✅ Enabled gradient checkpointing")
        
        return model
    
    def generate_completions(
        self,
        prompts: List[str],
        num_samples: int
    ) -> Dict:
        """
        Generate multiple completions for each prompt
        
        Args:
            prompts: List of prompts
            num_samples: Number of completions per prompt
            
        Returns:
            Dictionary with completions, log_probs, etc.
        """
        all_completions = []
        all_log_probs = []
        all_ref_log_probs = []
        
        # Tokenize prompts
        inputs = self.tokenizer(
            prompts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.policy_model.device)
        
        with torch.no_grad():
            for _ in range(num_samples):
                # Generate from policy model
                outputs = self.policy_model.generate(
                    **inputs,
                    max_new_tokens=self.grpo_config['max_new_tokens'],
                    temperature=self.grpo_config['temperature'],
                    top_p=self.grpo_config['top_p'],
                    do_sample=self.grpo_config['do_sample'],
                    pad_token_id=self.tokenizer.pad_token_id,
                    return_dict_in_generate=True,
                    output_scores=True
                )
                
                # Decode completions
                completions = self.tokenizer.batch_decode(
                    outputs.sequences,
                    skip_special_tokens=True
                )
                
                all_completions.append(completions)
                
                # TODO: Compute log probabilities for policy and reference
                # This requires more detailed implementation
        
        return {
            'completions': all_completions,
            'log_probs': all_log_probs,
            'ref_log_probs': all_ref_log_probs
        }
    
    def compute_advantages(
        self,
        rewards: List[List[float]]
    ) -> List[List[float]]:
        """
        Compute group-relative advantages
        
        This is the key innovation of GRPO!
        Instead of using a value function, we estimate the baseline
        as the mean reward of the group.
        
        Args:
            rewards: List of reward lists (batch_size x num_samples)
            
        Returns:
            Advantages for each completion
        """
        advantages = []
        
        for group_rewards in rewards:
            # Group statistics
            mean_reward = np.mean(group_rewards)
            std_reward = np.std(group_rewards) + 1e-8  # Avoid division by zero
            
            # Compute advantages
            group_advantages = [
                (r - mean_reward) / std_reward
                for r in group_rewards
            ]
            
            # Clip advantages for stability
            max_adv = self.grpo_config.get('advantage_clipping', 10.0)
            group_advantages = [
                np.clip(adv, -max_adv, max_adv)
                for adv in group_advantages
            ]
            
            advantages.append(group_advantages)
        
        return advantages
    
    def compute_loss(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        advantages: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute GRPO loss
        
        Loss = Policy Loss + KL Penalty
        
        Args:
            log_probs: Log probabilities from current policy
            old_log_probs: Log probabilities from old policy (for PPO clipping)
            ref_log_probs: Log probabilities from reference model
            advantages: Computed advantages
            
        Returns:
            Dictionary with loss components
        """
        # Ratio for PPO-style clipping
        ratio = torch.exp(log_probs - old_log_probs)
        
        # Clipped surrogate objective
        clip_ratio = torch.clamp(
            ratio,
            1.0 - self.cliprange,
            1.0 + self.cliprange
        )
        
        policy_loss_1 = -advantages * ratio
        policy_loss_2 = -advantages * clip_ratio
        policy_loss = torch.max(policy_loss_1, policy_loss_2).mean()
        
        # KL divergence penalty (from reference model)
        kl_div = (log_probs - ref_log_probs).mean()
        kl_penalty = self.kl_coef * kl_div
        
        # Total loss
        total_loss = policy_loss + kl_penalty
        
        return {
            'loss': total_loss,
            'policy_loss': policy_loss,
            'kl_div': kl_div,
            'kl_penalty': kl_penalty
        }
    
    def training_step(
        self,
        batch: Dict
    ) -> Dict:
        """
        Single training step
        
        Args:
            batch: Batch of training data
            
        Returns:
            Dictionary with metrics
        """
        prompts = batch['prompt']
        ground_truths = batch['answer']
        
        # Step 1: Generate completions
        generation_output = self.generate_completions(prompts, self.num_samples)
        
        # Step 2: Compute rewards
        all_rewards = []
        for prompt_completions, gt in zip(generation_output['completions'], ground_truths):
            rewards = self.reward_fn.compute_rewards_batch(
                prompt_completions,
                [gt] * len(prompt_completions)
            )
            all_rewards.append(rewards)
        
        # Step 3: Compute advantages
        advantages = self.compute_advantages(all_rewards)
        
        # Step 4: Update policy
        # TODO: Implement actual policy update with gradients
        # This requires computing log probs and backpropagating
        
        # For now, return metrics
        mean_reward = np.mean([np.mean(r) for r in all_rewards])
        mean_advantage = np.mean([np.mean(a) for a in advantages])
        
        return {
            'reward/mean': mean_reward,
            'advantage/mean': mean_advantage,
            'advantage/std': np.std([item for sublist in advantages for item in sublist])
        }
    
    def train(
        self,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 3
    ):
        """
        Main training loop
        
        Args:
            train_dataloader: Training data
            eval_dataloader: Evaluation data (optional)
            num_epochs: Number of training epochs
        """
        print("\n" + "=" * 80)
        print("Starting GRPO Training")
        print("=" * 80)
        print(f"Model: {self.config['model']['name']}")
        print(f"Samples per prompt: {self.num_samples}")
        print(f"KL coefficient: {self.kl_coef}")
        print(f"Epochs: {num_epochs}")
        print("=" * 80 + "\n")
        
        self.policy_model.train()
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            print(f"\n📚 Epoch {epoch + 1}/{num_epochs}")
            
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}")
            
            for batch_idx, batch in enumerate(progress_bar):
                # Training step
                metrics = self.training_step(batch)
                
                # Update progress bar
                progress_bar.set_postfix({
                    'reward': f"{metrics['reward/mean']:.3f}",
                    'adv': f"{metrics['advantage/mean']:.3f}"
                })
                
                # Log metrics
                if self.use_wandb:
                    wandb.log(metrics, step=self.global_step)
                
                self.global_step += 1
                
                # Save checkpoint
                if self.global_step % self.config['training']['save_steps'] == 0:
                    self.save_checkpoint(f"step_{self.global_step}")
                
                # Evaluate
                if eval_dataloader and self.global_step % self.config['training']['eval_steps'] == 0:
                    self.evaluate(eval_dataloader)
        
        # Save final model
        self.save_checkpoint("final")
        print("\n✅ Training completed!")
    
    def evaluate(self, eval_dataloader: DataLoader):
        """Evaluate model"""
        self.policy_model.eval()
        # TODO: Implement evaluation
        self.policy_model.train()
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint"""
        save_path = os.path.join(self.output_dir, name)
        os.makedirs(save_path, exist_ok=True)
        
        self.policy_model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        
        print(f"💾 Saved checkpoint to: {save_path}")


# Main training function
def train_grpo(
    config_path: str = "./config/model_config.yaml"
):
    """
    Run GRPO training
    
    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load GRPO config
    with open("./config/grpo_config.yaml", 'r') as f:
        grpo_config = yaml.safe_load(f)
    
    config['grpo'] = grpo_config['grpo']
    
    # Create reward function
    reward_fn = MathRewardFunction()
    
    # Create trainer
    trainer = GRPOTrainer(
        model_name=config['model']['name'],
        config=config,
        reward_fn=reward_fn,
        output_dir=config['training']['output_dir'],
        use_wandb=config['wandb']['enabled']
    )
    
    # TODO: Load data
    # train_dataloader = ...
    # eval_dataloader = ...
    
    # Start training
    # trainer.train(train_dataloader, eval_dataloader)
    
    print("Trainer initialized successfully!")
    print("Note: Complete implementation requires data loading")


if __name__ == "__main__":
    train_grpo()
