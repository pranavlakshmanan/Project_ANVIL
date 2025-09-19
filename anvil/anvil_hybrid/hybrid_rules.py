"""
Hybrid Rule System for ANVIL
Combines WorldCloner's AABI rules with COSMOS's symbolic attributes
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum

from ..worldcloner.symbolic_world_model import AABI, Rule as WorldClonerRule
from ..cosmos.symbolic_labeling import SymbolicLabelingModule


class RuleType(Enum):
    GEOMETRIC = "geometric"      # AABI-based rules
    SYMBOLIC = "symbolic"        # Attribute-based rules  
    HYBRID = "hybrid"           # Combined rules


@dataclass
class SymbolicCondition:
    """Symbolic condition for rule matching"""
    attribute_type: str  # color, shape, size, material
    attribute_value: str # red, circle, small, etc.
    confidence: float = 1.0


@dataclass
class HybridRule:
    """
    Hybrid rule format: <P_symbolic, P_AABI, a, e>
    Combines discrete attribute preconditions with geometric AABI preconditions
    """
    # Symbolic preconditions
    symbolic_conditions: List[SymbolicCondition]
    
    # Geometric preconditions (from WorldCloner)
    aabi_condition: Optional[AABI]
    
    # Action condition
    action_condition: int
    
    # Effect (can be symbolic or numeric)
    effect: Union[np.ndarray, Dict[str, Any]]
    
    # Rule metadata
    rule_type: RuleType
    confidence: float = 1.0
    usage_count: int = 0
    success_count: int = 0
    
    def applies_symbolic(self, symbolic_attributes: Dict[str, str]) -> bool:
        """Check if symbolic conditions are satisfied"""
        if not self.symbolic_conditions:
            return True
            
        for condition in self.symbolic_conditions:
            if condition.attribute_type not in symbolic_attributes:
                return False
            if symbolic_attributes[condition.attribute_type] != condition.attribute_value:
                return False
        return True
    
    def applies_geometric(self, state: np.ndarray) -> bool:
        """Check if geometric AABI condition is satisfied"""
        if self.aabi_condition is None:
            return True
        return self.aabi_condition.contains(state)
    
    def applies(self, 
                state: np.ndarray, 
                action: int, 
                symbolic_attributes: Optional[Dict[str, str]] = None) -> bool:
        """Check if rule applies to given state-action-attributes"""
        # Check action
        if self.action_condition != action:
            return False
            
        # Check geometric condition
        if not self.applies_geometric(state):
            return False
            
        # Check symbolic conditions
        if symbolic_attributes is not None and not self.applies_symbolic(symbolic_attributes):
            return False
            
        return True
    
    def update_confidence(self, success: bool):
        """Update rule confidence based on success/failure"""
        self.usage_count += 1
        if success:
            self.success_count += 1
        
        # Compute confidence as success rate with smoothing
        alpha = 0.1  # Smoothing factor
        empirical_success_rate = self.success_count / self.usage_count
        self.confidence = (1 - alpha) * self.confidence + alpha * empirical_success_rate


class HybridRuleEngine:
    """
    Rule engine that manages hybrid rules and dual-path rule firing
    """
    
    def __init__(self,
                 max_rules: int = 1000,
                 confidence_threshold: float = 0.3,
                 symbolic_weight: float = 0.7,
                 geometric_weight: float = 0.3):
        
        self.max_rules = max_rules
        self.confidence_threshold = confidence_threshold
        self.symbolic_weight = symbolic_weight
        self.geometric_weight = geometric_weight
        
        # Rule storage
        self.hybrid_rules: List[HybridRule] = []
        self.rule_index_by_type = {
            RuleType.GEOMETRIC: [],
            RuleType.SYMBOLIC: [],
            RuleType.HYBRID: []
        }
        
        # Statistics
        self.rule_firing_stats = {
            'total_firings': 0,
            'successful_firings': 0,
            'symbolic_firings': 0,
            'geometric_firings': 0,
            'hybrid_firings': 0
        }
    
    def add_rule(self, rule: HybridRule):
        """Add a new hybrid rule to the engine"""
        if len(self.hybrid_rules) >= self.max_rules:
            # Remove least confident rule
            min_confidence_idx = min(range(len(self.hybrid_rules)),
                                   key=lambda i: self.hybrid_rules[i].confidence)
            removed_rule = self.hybrid_rules.pop(min_confidence_idx)
            self._remove_from_index(removed_rule, min_confidence_idx)
        
        # Add new rule
        rule_idx = len(self.hybrid_rules)
        self.hybrid_rules.append(rule)
        self.rule_index_by_type[rule.rule_type].append(rule_idx)
    
    def _remove_from_index(self, rule: HybridRule, rule_idx: int):
        """Remove rule from type index"""
        if rule_idx in self.rule_index_by_type[rule.rule_type]:
            self.rule_index_by_type[rule.rule_type].remove(rule_idx)
    
    def find_applicable_rules(self,
                            state: np.ndarray,
                            action: int,
                            symbolic_attributes: Optional[Dict[str, str]] = None,
                            rule_types: Optional[List[RuleType]] = None) -> List[Tuple[int, HybridRule]]:
        """
        Find all applicable rules using dual-path firing mechanism
        """
        if rule_types is None:
            rule_types = [RuleType.GEOMETRIC, RuleType.SYMBOLIC, RuleType.HYBRID]
        
        applicable_rules = []
        
        for rule_type in rule_types:
            for rule_idx in self.rule_index_by_type[rule_type]:
                rule = self.hybrid_rules[rule_idx]
                
                if rule.confidence < self.confidence_threshold:
                    continue
                
                if rule.applies(state, action, symbolic_attributes):
                    applicable_rules.append((rule_idx, rule))
        
        return applicable_rules
    
    def predict_with_hybrid_rules(self,
                                state: np.ndarray,
                                action: int,
                                symbolic_attributes: Optional[Dict[str, str]] = None) -> Tuple[Any, float, Dict]:
        """
        Make prediction using hybrid rule firing
        Returns prediction, confidence, and metadata
        """
        applicable_rules = self.find_applicable_rules(state, action, symbolic_attributes)
        
        if not applicable_rules:
            return None, 0.0, {'reason': 'no_applicable_rules'}
        
        # Separate rules by type
        geometric_rules = [(idx, rule) for idx, rule in applicable_rules 
                          if rule.rule_type == RuleType.GEOMETRIC]
        symbolic_rules = [(idx, rule) for idx, rule in applicable_rules 
                         if rule.rule_type == RuleType.SYMBOLIC]
        hybrid_rules = [(idx, rule) for idx, rule in applicable_rules 
                       if rule.rule_type == RuleType.HYBRID]
        
        predictions = []
        weights = []
        
        # Geometric predictions
        if geometric_rules:
            best_geometric = max(geometric_rules, key=lambda x: x[1].confidence)
            predictions.append(best_geometric[1].effect)
            weights.append(self.geometric_weight * best_geometric[1].confidence)
            self.rule_firing_stats['geometric_firings'] += 1
        
        # Symbolic predictions  
        if symbolic_rules:
            best_symbolic = max(symbolic_rules, key=lambda x: x[1].confidence)
            predictions.append(best_symbolic[1].effect)
            weights.append(self.symbolic_weight * best_symbolic[1].confidence)
            self.rule_firing_stats['symbolic_firings'] += 1
        
        # Hybrid predictions (get full weight)
        if hybrid_rules:
            best_hybrid = max(hybrid_rules, key=lambda x: x[1].confidence)
            predictions.append(best_hybrid[1].effect)
            weights.append(best_hybrid[1].confidence)
            self.rule_firing_stats['hybrid_firings'] += 1
        
        # Combine predictions
        if len(predictions) == 1:
            final_prediction = predictions[0]
            final_confidence = weights[0]
        else:
            # Weighted combination for multiple predictions
            total_weight = sum(weights)
            if isinstance(predictions[0], np.ndarray):
                # Numeric effects
                final_prediction = sum(p * w for p, w in zip(predictions, weights)) / total_weight
            else:
                # Take highest weighted prediction for symbolic effects
                best_idx = np.argmax(weights)
                final_prediction = predictions[best_idx]
            final_confidence = total_weight / len(predictions)
        
        self.rule_firing_stats['total_firings'] += 1
        
        metadata = {
            'num_applicable_rules': len(applicable_rules),
            'rule_types_used': [rule.rule_type.value for _, rule in applicable_rules],
            'geometric_rules': len(geometric_rules),
            'symbolic_rules': len(symbolic_rules),
            'hybrid_rules': len(hybrid_rules)
        }
        
        return final_prediction, final_confidence, metadata
    
    def create_geometric_rule(self,
                            state: np.ndarray,
                            action: int,
                            effect: np.ndarray,
                            expansion_factor: float = 1.1) -> HybridRule:
        """Create a geometric (AABI-based) rule"""
        epsilon = 1e-6
        aabi = AABI(
            lower_bounds=state - epsilon,
            upper_bounds=state + epsilon
        )
        
        return HybridRule(
            symbolic_conditions=[],
            aabi_condition=aabi,
            action_condition=action,
            effect=effect.copy(),
            rule_type=RuleType.GEOMETRIC,
            confidence=1.0
        )
    
    def create_symbolic_rule(self,
                           symbolic_attributes: Dict[str, str],
                           action: int,
                           effect: Any) -> HybridRule:
        """Create a symbolic (attribute-based) rule"""
        conditions = []
        for attr_type, attr_value in symbolic_attributes.items():
            conditions.append(SymbolicCondition(attr_type, attr_value))
        
        return HybridRule(
            symbolic_conditions=conditions,
            aabi_condition=None,
            action_condition=action,
            effect=effect,
            rule_type=RuleType.SYMBOLIC,
            confidence=1.0
        )
    
    def create_hybrid_rule(self,
                         state: np.ndarray,
                         symbolic_attributes: Dict[str, str],
                         action: int,
                         effect: Any,
                         expansion_factor: float = 1.1) -> HybridRule:
        """Create a hybrid rule with both geometric and symbolic conditions"""
        # Create AABI condition
        epsilon = 1e-6
        aabi = AABI(
            lower_bounds=state - epsilon,
            upper_bounds=state + epsilon
        )
        
        # Create symbolic conditions
        conditions = []
        for attr_type, attr_value in symbolic_attributes.items():
            if attr_value != "none" and attr_value != "unknown":  # Filter out non-informative attributes
                conditions.append(SymbolicCondition(attr_type, attr_value))
        
        return HybridRule(
            symbolic_conditions=conditions,
            aabi_condition=aabi,
            action_condition=action,
            effect=effect,
            rule_type=RuleType.HYBRID,
            confidence=1.0
        )
    
    def update_rule_confidences(self,
                              state: np.ndarray,
                              action: int,
                              actual_effect: Any,
                              symbolic_attributes: Optional[Dict[str, str]] = None,
                              tolerance: float = 0.1):
        """Update confidence of applicable rules based on observed outcome"""
        applicable_rules = self.find_applicable_rules(state, action, symbolic_attributes)
        
        for rule_idx, rule in applicable_rules:
            # Check if prediction was accurate
            if isinstance(rule.effect, np.ndarray) and isinstance(actual_effect, np.ndarray):
                error = np.linalg.norm(rule.effect - actual_effect)
                success = error < tolerance
            else:
                success = rule.effect == actual_effect
            
            rule.update_confidence(success)
            
            if success:
                self.rule_firing_stats['successful_firings'] += 1
    
    def get_rule_statistics(self) -> Dict[str, Any]:
        """Get comprehensive rule engine statistics"""
        if not self.hybrid_rules:
            return {"num_rules": 0}
        
        confidences = [rule.confidence for rule in self.hybrid_rules]
        usage_counts = [rule.usage_count for rule in self.hybrid_rules]
        
        stats = {
            'num_rules': len(self.hybrid_rules),
            'rules_by_type': {
                rule_type.value: len(indices) 
                for rule_type, indices in self.rule_index_by_type.items()
            },
            'avg_confidence': np.mean(confidences),
            'min_confidence': np.min(confidences),
            'max_confidence': np.max(confidences),
            'total_usage': np.sum(usage_counts),
            'firing_statistics': self.rule_firing_stats.copy()
        }
        
        # Success rate
        if self.rule_firing_stats['total_firings'] > 0:
            stats['success_rate'] = (self.rule_firing_stats['successful_firings'] / 
                                    self.rule_firing_stats['total_firings'])
        else:
            stats['success_rate'] = 0.0
        
        return stats
    
    def clear_low_confidence_rules(self, min_confidence: float = 0.1):
        """Remove rules with confidence below threshold"""
        indices_to_remove = []
        for i, rule in enumerate(self.hybrid_rules):
            if rule.confidence < min_confidence:
                indices_to_remove.append(i)
        
        # Remove in reverse order to maintain indices
        for i in reversed(indices_to_remove):
            removed_rule = self.hybrid_rules.pop(i)
            self._remove_from_index(removed_rule, i)
        
        print(f"Removed {len(indices_to_remove)} low-confidence rules")
    
    def visualize_rules(self, max_rules: int = 10) -> str:
        """Generate human-readable representation of top rules"""
        if not self.hybrid_rules:
            return "No rules in engine"
        
        # Sort by confidence
        sorted_rules = sorted(enumerate(self.hybrid_rules), 
                            key=lambda x: x[1].confidence, reverse=True)
        
        output = f"Hybrid Rule Engine ({len(self.hybrid_rules)} rules):\n"
        output += "=" * 60 + "\n"
        
        for i, (rule_idx, rule) in enumerate(sorted_rules[:max_rules]):
            output += f"Rule {rule_idx} ({rule.rule_type.value}, conf: {rule.confidence:.3f}, usage: {rule.usage_count}):\n"
            
            # Symbolic conditions
            if rule.symbolic_conditions:
                output += "  Symbolic: " + ", ".join(
                    f"{cond.attribute_type}={cond.attribute_value}" 
                    for cond in rule.symbolic_conditions
                ) + "\n"
            
            # Geometric conditions
            if rule.aabi_condition:
                output += f"  Geometric: {rule.aabi_condition.lower_bounds} to {rule.aabi_condition.upper_bounds}\n"
            
            output += f"  Action: {rule.action_condition}\n"
            output += f"  Effect: {rule.effect}\n"
            output += "\n"
        
        return output