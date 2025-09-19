"""
Symbolic World Model for WorldCloner
Implements rule-based representation with Axis-Aligned Bounding Intervals (AABIs)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class AABI:
    """Axis-Aligned Bounding Interval for state preconditions"""
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    
    def __post_init__(self):
        assert len(self.lower_bounds) == len(self.upper_bounds)
        assert np.all(self.lower_bounds <= self.upper_bounds)
    
    def contains(self, state: np.ndarray) -> bool:
        """Check if state falls within AABI bounds"""
        return np.all(state >= self.lower_bounds) and np.all(state <= self.upper_bounds)
    
    def expand(self, state: np.ndarray, expansion_factor: float = 1.1) -> 'AABI':
        """Expand AABI to include new state"""
        new_lower = np.minimum(self.lower_bounds, state)
        new_upper = np.maximum(self.upper_bounds, state)
        
        # Apply expansion factor for generalization
        center = (new_lower + new_upper) / 2
        half_width = (new_upper - new_lower) / 2
        expanded_half_width = half_width * expansion_factor
        
        return AABI(
            lower_bounds=center - expanded_half_width,
            upper_bounds=center + expanded_half_width
        )
    
    def intersects(self, other: 'AABI') -> bool:
        """Check if this AABI intersects with another"""
        return np.all(self.lower_bounds <= other.upper_bounds) and \
               np.all(other.lower_bounds <= self.upper_bounds)
    
    def volume(self) -> float:
        """Calculate AABI volume"""
        return np.prod(self.upper_bounds - self.lower_bounds)


@dataclass
class Rule:
    """Symbolic rule representation: <c_s, c_a, e>"""
    state_condition: AABI  # c_s: state precondition
    action_condition: int  # c_a: action precondition  
    effect: np.ndarray     # e: state difference (s' - s)
    confidence: float = 1.0
    usage_count: int = 0
    
    def applies(self, state: np.ndarray, action: int) -> bool:
        """Check if rule applies to given state-action pair"""
        return (self.action_condition == action and 
                self.state_condition.contains(state))
    
    def predict_next_state(self, state: np.ndarray) -> np.ndarray:
        """Predict next state using rule effect"""
        return state + self.effect
    
    def update_confidence(self, correct: bool, decay: float = 0.95):
        """Update rule confidence based on prediction accuracy"""
        self.usage_count += 1
        if correct:
            self.confidence = min(1.0, self.confidence + 0.1)
        else:
            self.confidence *= decay


class SymbolicWorldModel:
    """
    Symbolic World Model maintaining a set of rules for world dynamics
    """
    
    def __init__(self, 
                 state_dim: int,
                 action_dim: int,
                 max_rules: int = 1000,
                 expansion_factor: float = 1.1):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_rules = max_rules
        self.expansion_factor = expansion_factor
        
        self.rules: List[Rule] = []
        self.prediction_history: List[Dict] = []
        
    def add_rule(self, rule: Rule):
        """Add new rule to the model"""
        if len(self.rules) >= self.max_rules:
            # Remove least confident rule
            min_confidence_idx = min(range(len(self.rules)), 
                                   key=lambda i: self.rules[i].confidence)
            self.rules.pop(min_confidence_idx)
        
        self.rules.append(rule)
    
    def find_applicable_rules(self, state: np.ndarray, action: int) -> List[Rule]:
        """Find all rules that apply to given state-action pair"""
        return [rule for rule in self.rules 
                if rule.applies(state, action)]
    
    def predict(self, state: np.ndarray, action: int) -> Tuple[np.ndarray, float]:
        """
        Predict next state using applicable rules
        Returns prediction and confidence
        """
        applicable_rules = self.find_applicable_rules(state, action)
        
        if not applicable_rules:
            # No applicable rules - return state unchanged with low confidence
            return state.copy(), 0.0
        
        # Use highest confidence rule
        best_rule = max(applicable_rules, key=lambda r: r.confidence)
        prediction = best_rule.predict_next_state(state)
        
        return prediction, best_rule.confidence
    
    def update_rule_confidences(self, 
                              state: np.ndarray, 
                              action: int, 
                              next_state: np.ndarray,
                              tolerance: float = 0.1):
        """Update confidence of applicable rules based on observed transition"""
        applicable_rules = self.find_applicable_rules(state, action)
        
        for rule in applicable_rules:
            predicted = rule.predict_next_state(state)
            error = np.linalg.norm(predicted - next_state)
            correct = error < tolerance
            rule.update_confidence(correct)
    
    def get_rule_statistics(self) -> Dict[str, Any]:
        """Get statistics about current rule set"""
        if not self.rules:
            return {"num_rules": 0, "avg_confidence": 0.0}
        
        confidences = [rule.confidence for rule in self.rules]
        usage_counts = [rule.usage_count for rule in self.rules]
        
        return {
            "num_rules": len(self.rules),
            "avg_confidence": np.mean(confidences),
            "min_confidence": np.min(confidences),
            "max_confidence": np.max(confidences),
            "total_usage": np.sum(usage_counts),
            "avg_usage": np.mean(usage_counts)
        }
    
    def visualize_rules(self, state_labels: Optional[List[str]] = None) -> str:
        """Generate human-readable representation of rules"""
        if not self.rules:
            return "No rules in model"
        
        output = f"Symbolic World Model ({len(self.rules)} rules):\n"
        output += "=" * 50 + "\n"
        
        for i, rule in enumerate(self.rules):
            output += f"Rule {i+1} (confidence: {rule.confidence:.3f}, usage: {rule.usage_count}):\n"
            output += f"  Action: {rule.action_condition}\n"
            output += f"  State bounds: {rule.state_condition.lower_bounds} to {rule.state_condition.upper_bounds}\n"
            output += f"  Effect: {rule.effect}\n"
            output += "\n"
        
        return output
    
    def save_model(self, filepath: str):
        """Save model to file"""
        model_data = {
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'max_rules': self.max_rules,
            'expansion_factor': self.expansion_factor,
            'rules': []
        }
        
        for rule in self.rules:
            rule_data = {
                'state_condition': {
                    'lower_bounds': rule.state_condition.lower_bounds.tolist(),
                    'upper_bounds': rule.state_condition.upper_bounds.tolist()
                },
                'action_condition': rule.action_condition,
                'effect': rule.effect.tolist(),
                'confidence': rule.confidence,
                'usage_count': rule.usage_count
            }
            model_data['rules'].append(rule_data)
        
        np.save(filepath, model_data)
    
    def load_model(self, filepath: str):
        """Load model from file"""
        model_data = np.load(filepath, allow_pickle=True).item()
        
        self.state_dim = model_data['state_dim']
        self.action_dim = model_data['action_dim'] 
        self.max_rules = model_data['max_rules']
        self.expansion_factor = model_data['expansion_factor']
        
        self.rules = []
        for rule_data in model_data['rules']:
            aabi = AABI(
                lower_bounds=np.array(rule_data['state_condition']['lower_bounds']),
                upper_bounds=np.array(rule_data['state_condition']['upper_bounds'])
            )
            rule = Rule(
                state_condition=aabi,
                action_condition=rule_data['action_condition'],
                effect=np.array(rule_data['effect']),
                confidence=rule_data['confidence'],
                usage_count=rule_data['usage_count']
            )
            self.rules.append(rule)