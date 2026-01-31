"""
Reward Function for Mathematical Reasoning

This module implements reward functions for evaluating mathematical solutions.
It extracts answers from model outputs and compares them with ground truth.

Key Features:
- Extract answers from \\boxed{} format
- Symbolic mathematics comparison using sympy
- Handle multiple mathematical formats (fractions, decimals, expressions)
- Robust normalization and equivalence checking
"""

import re
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr
from typing import Union, Optional
import numpy as np


class MathRewardFunction:
    """
    Reward function for mathematical problems
    
    This class provides methods to:
    1. Extract answers from model completions
    2. Normalize mathematical expressions
    3. Compare answers for equivalence
    4. Compute rewards
    """
    
    def __init__(
        self,
        reward_correct: float = 1.0,
        reward_incorrect: float = 0.0,
        use_length_penalty: bool = False,
        length_threshold: int = 512,
        length_penalty_factor: float = 0.2
    ):
        """
        Initialize reward function
        
        Args:
            reward_correct: Reward for correct answer
            reward_incorrect: Reward for incorrect answer  
            use_length_penalty: Whether to penalize long solutions
            length_threshold: Token count threshold for length penalty
            length_penalty_factor: How much to penalize long solutions
        """
        self.reward_correct = reward_correct
        self.reward_incorrect = reward_incorrect
        self.use_length_penalty = use_length_penalty
        self.length_threshold = length_threshold
        self.length_penalty_factor = length_penalty_factor
    
    def extract_boxed_answer(self, text: str) -> Optional[str]:
        """
        Extract answer from \\boxed{} format
        
        Args:
            text: Model completion text
            
        Returns:
            Extracted answer or None if not found
        """
        # Try to find \\boxed{...}
        pattern = r'\\boxed\{([^}]+)\}'
        matches = re.findall(pattern, text)
        
        if matches:
            # Return the last boxed answer (usually the final answer)
            return matches[-1].strip()
        
        # Fallback: try to find answer at the end
        # Look for patterns like "The answer is X" or "Therefore, X"
        patterns = [
            r'(?:answer|Answer|ANSWER)\s*(?:is|=|:)\s*([^\n\.]+)',
            r'(?:therefore|Therefore|THEREFORE)\s*,?\s*([^\n\.]+)',
            r'(?:final|Final|FINAL)\s*(?:answer|Answer)\s*(?:is|=|:)\s*([^\n\.]+)'
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            if matches:
                return matches[-1].strip()
        
        return None
    
    def normalize_answer(self, answer: str) -> Optional[str]:
        """
        Normalize a mathematical answer for comparison
        
        Args:
            answer: Raw answer string
            
        Returns:
            Normalized answer or None if parsing fails
        """
        if not answer:
            return None
        
        # Remove LaTeX formatting
        answer = answer.replace('\\$', '').replace('$', '')
        answer = answer.replace('\\,', '').replace(',', '')
        answer = answer.strip()
        
        try:
            # Try to parse as sympy expression
            expr = parse_expr(answer)
            # Simplify and return canonical form
            return str(sp.simplify(expr))
        except:
            pass
        
        try:
            # Try to evaluate as number
            value = float(answer)
            # Format to remove trailing zeros
            return str(value).rstrip('0').rstrip('.')
        except:
            pass
        
        # Return cleaned string as fallback
        return re.sub(r'\s+', '', answer.lower())
    
    def check_equivalence(
        self,
        predicted: str,
        ground_truth: str,
        tolerance: float = 1e-6
    ) -> bool:
        """
        Check if two answers are mathematically equivalent
        
        Args:
            predicted: Model's answer
            ground_truth: Correct answer
            tolerance: Numerical tolerance for floating point comparison
            
        Returns:
            True if answers are equivalent
        """
        # Normalize both answers
        pred_norm = self.normalize_answer(predicted)
        truth_norm = self.normalize_answer(ground_truth)
        
        if pred_norm is None or truth_norm is None:
            return False
        
        # Direct string match
        if pred_norm == truth_norm:
            return True
        
        try:
            # Try symbolic comparison
            pred_expr = parse_expr(predicted)
            truth_expr = parse_expr(ground_truth)
            
            # Check if symbolically equal
            if sp.simplify(pred_expr - truth_expr) == 0:
                return True
                
            # Check numerical equivalence for non-symbolic expressions
            try:
                pred_val = float(pred_expr.evalf())
                truth_val = float(truth_expr.evalf())
                return abs(pred_val - truth_val) < tolerance
            except:
                pass
                
        except:
            pass
        
        # Try numerical comparison as fallback
        try:
            pred_num = float(predicted)
            truth_num = float(ground_truth)
            return abs(pred_num - truth_num) < tolerance
        except:
            pass
        
        return False
    
    def compute_reward(
        self,
        completion: str,
        ground_truth: str,
        length: Optional[int] = None
    ) -> float:
        """
        Compute reward for a completion
        
        Args:
            completion: Model's full completion
            ground_truth: Correct answer
            length: Token length of completion (optional)
            
        Returns:
            Reward value
        """
        # Extract predicted answer
        predicted = self.extract_boxed_answer(completion)
        
        if predicted is None:
            # No answer found - incorrect
            return self.reward_incorrect
        
        # Check correctness
        is_correct = self.check_equivalence(predicted, ground_truth)
        
        if not is_correct:
            return self.reward_incorrect
        
        # Base reward for correct answer
        reward = self.reward_correct
        
        # Apply length penalty if enabled
        if self.use_length_penalty and length is not None:
            if length > self.length_threshold:
                penalty = (length - self.length_threshold) / self.length_threshold
                penalty = min(penalty * self.length_penalty_factor, self.reward_correct * 0.5)
                reward -= penalty
        
        return max(reward, 0.0)  # Ensure non-negative
    
    def compute_rewards_batch(
        self,
        completions: list,
        ground_truths: list,
        lengths: Optional[list] = None
    ) -> list:
        """
        Compute rewards for a batch of completions
        
        Args:
            completions: List of model completions
            ground_truths: List of correct answers
            lengths: Optional list of completion lengths
            
        Returns:
            List of rewards
        """
        if lengths is None:
            lengths = [None] * len(completions)
        
        rewards = []
        for completion, truth, length in zip(completions, ground_truths, lengths):
            reward = self.compute_reward(completion, truth, length)
            rewards.append(reward)
        
        return rewards


# Convenience functions
def create_reward_function(config: dict = None) -> MathRewardFunction:
    """
    Create reward function from configuration
    
    Args:
        config: Configuration dictionary
        
    Returns:
        MathRewardFunction instance
    """
    if config is None:
        config = {}
    
    return MathRewardFunction(
        reward_correct=config.get('reward_correct', 1.0),
        reward_incorrect=config.get('reward_incorrect', 0.0),
        use_length_penalty=config.get('use_length_penalty', False),
        length_threshold=config.get('length_threshold', 512),
        length_penalty_factor=config.get('length_penalty_factor', 0.2)
    )


# Example usage
if __name__ == "__main__":
    # Test the reward function
    reward_fn = MathRewardFunction()
    
    # Test cases
    test_cases = [
        {
            'completion': 'The calculation gives us \\boxed{42}',
            'ground_truth': '42',
            'expected': 1.0
        },
        {
            'completion': 'Step 1: ... Step 2: ... Therefore \\boxed{\\frac{1}{2}}',
            'ground_truth': '0.5',
            'expected': 1.0
        },
        {
            'completion': 'The answer is \\boxed{100}',
            'ground_truth': '42',
            'expected': 0.0
        },
        {
            'completion': 'No boxed answer here!',
            'ground_truth': '42',
            'expected': 0.0
        }
    ]
    
    print("Testing Mathematical Reward Function")
    print("=" * 60)
    
    for i, test in enumerate(test_cases, 1):
        reward = reward_fn.compute_reward(
            test['completion'],
            test['ground_truth']
        )
        status = "✅" if reward == test['expected'] else "❌"
        print(f"\nTest {i}: {status}")
        print(f"  Completion: {test['completion'][:50]}...")
        print(f"  Ground Truth: {test['ground_truth']}")
        print(f"  Expected: {test['expected']}, Got: {reward}")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
