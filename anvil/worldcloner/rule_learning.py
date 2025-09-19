"""
Rule Learning Algorithm for WorldCloner
Implements Algorithm 1 from the WorldCloner paper
"""

import numpy as np
from typing import List, Tuple, Optional, Set
from collections import defaultdict
import copy

from .symbolic_world_model import SymbolicWorldModel, Rule, AABI


class RuleLearningAlgorithm:
    """
    Implements the rule learning algorithm from WorldCloner paper
    Handles rule creation, relaxation, and collision resolution
    """
    
    def __init__(self, 
                 world_model: SymbolicWorldModel,
                 tolerance: float = 0.1,
                 min_cut_threshold: float = 0.01):
        self.world_model = world_model
        self.tolerance = tolerance
        self.min_cut_threshold = min_cut_threshold
        
        # Track state-action-effect experiences
        self.experiences: List[Tuple[np.ndarray, int, np.ndarray]] = []
        
    def learn_from_experience(self, 
                            state: np.ndarray, 
                            action: int, 
                            next_state: np.ndarray) -> str:
        """
        Main learning function implementing Algorithm 1
        Returns: action taken ("no_change", "create", "relax", "collision")
        """
        effect = next_state - state
        
        # Store experience
        self.experiences.append((state.copy(), action, effect.copy()))
        
        # Check for No Change case
        if np.allclose(effect, 0, atol=self.tolerance):
            return self._handle_no_change(state, action)
        
        # Find applicable rules
        applicable_rules = self.world_model.find_applicable_rules(state, action)
        
        if not applicable_rules:
            # Rule Creation
            return self._create_rule(state, action, effect)
        
        # Check if any rule predicts the correct effect
        for rule in applicable_rules:
            if np.allclose(rule.effect, effect, atol=self.tolerance):
                # Rule matches - update confidence
                rule.update_confidence(True)
                return "no_change"
        
        # Check for rule relaxation vs collision
        conflicting_rules = [rule for rule in applicable_rules 
                           if not np.allclose(rule.effect, effect, atol=self.tolerance)]
        
        if len(conflicting_rules) == 1:
            # Single conflicting rule - try relaxation
            return self._relax_rule(conflicting_rules[0], state, action, effect)
        else:
            # Multiple conflicting rules - handle collision
            return self._resolve_collision(conflicting_rules, state, action, effect)
    
    def _handle_no_change(self, state: np.ndarray, action: int) -> str:
        """Handle case where effect is zero (no state change)"""
        zero_effect = np.zeros_like(state)
        applicable_rules = self.world_model.find_applicable_rules(state, action)
        
        # Look for existing no-change rule
        no_change_rules = [rule for rule in applicable_rules 
                          if np.allclose(rule.effect, zero_effect, atol=self.tolerance)]
        
        if no_change_rules:
            # Update existing no-change rule
            best_rule = max(no_change_rules, key=lambda r: r.confidence)
            best_rule.update_confidence(True)
            return "no_change"
        else:
            # Create new no-change rule
            return self._create_rule(state, action, zero_effect)
    
    def _create_rule(self, state: np.ndarray, action: int, effect: np.ndarray) -> str:
        """Create new rule for state-action-effect tuple"""
        # Create tight AABI around current state
        epsilon = 1e-6  # Small epsilon for initial bounds
        aabi = AABI(
            lower_bounds=state - epsilon,
            upper_bounds=state + epsilon
        )
        
        new_rule = Rule(
            state_condition=aabi,
            action_condition=action,
            effect=effect.copy(),
            confidence=1.0
        )
        
        self.world_model.add_rule(new_rule)
        return "create"
    
    def _relax_rule(self, rule: Rule, state: np.ndarray, action: int, effect: np.ndarray) -> str:
        """
        Relax rule by expanding AABI to include new state
        Only if the effects are similar enough
        """
        # Check if effects are similar enough for relaxation
        effect_similarity = np.linalg.norm(rule.effect - effect)
        
        if effect_similarity > self.tolerance * 2:
            # Effects too different - treat as collision
            return self._resolve_collision([rule], state, action, effect)
        
        # Expand AABI to include new state
        rule.state_condition = rule.state_condition.expand(
            state, self.world_model.expansion_factor
        )
        
        # Update effect as weighted average
        weight = 0.1  # Learning rate for effect update
        rule.effect = (1 - weight) * rule.effect + weight * effect
        rule.update_confidence(True)
        
        return "relax"
    
    def _resolve_collision(self, 
                          conflicting_rules: List[Rule], 
                          state: np.ndarray, 
                          action: int, 
                          effect: np.ndarray) -> str:
        """
        Resolve collision by partitioning rule space using min-cut
        """
        if len(conflicting_rules) == 1:
            rule = conflicting_rules[0]
            
            # Try to split rule using geometric hyperplane separation
            partition_success = self._split_rule_geometrically(
                rule, state, action, effect
            )
            
            if partition_success:
                return "collision"
            else:
                # Fallback: create new rule
                return self._create_rule(state, action, effect)
        
        # Multiple conflicting rules - more complex resolution needed
        # For now, create new rule with tight bounds
        return self._create_rule(state, action, effect)
    
    def _split_rule_geometrically(self, 
                                rule: Rule, 
                                new_state: np.ndarray, 
                                action: int, 
                                new_effect: np.ndarray) -> bool:
        """
        Split rule using geometric hyperplane separation
        Returns True if split was successful
        """
        # Find all experiences that used this rule
        rule_experiences = []
        for exp_state, exp_action, exp_effect in self.experiences:
            if (exp_action == rule.action_condition and 
                rule.state_condition.contains(exp_state)):
                rule_experiences.append((exp_state, exp_action, exp_effect))
        
        if len(rule_experiences) < 2:
            return False
        
        # Separate experiences by effect similarity
        group1 = []  # Similar to original rule effect
        group2 = []  # Similar to new effect
        
        for exp_state, exp_action, exp_effect in rule_experiences:
            dist_to_rule = np.linalg.norm(exp_effect - rule.effect)
            dist_to_new = np.linalg.norm(exp_effect - new_effect)
            
            if dist_to_rule <= dist_to_new:
                group1.append((exp_state, exp_action, exp_effect))
            else:
                group2.append((exp_state, exp_action, exp_effect))
        
        # Add new experience to group2
        group2.append((new_state, action, new_effect))
        
        if len(group1) == 0 or len(group2) == 0:
            return False
        
        # Create hyperplane separation
        try:
            hyperplane = self._find_separating_hyperplane(group1, group2)
            if hyperplane is not None:
                self._split_rule_with_hyperplane(rule, hyperplane, group1, group2)
                return True
        except:
            pass
        
        return False
    
    def _find_separating_hyperplane(self, 
                                  group1: List[Tuple], 
                                  group2: List[Tuple]) -> Optional[Tuple[np.ndarray, float]]:
        """
        Find hyperplane that separates two groups of states
        Returns (normal_vector, offset) or None if no separation found
        """
        states1 = np.array([exp[0] for exp in group1])
        states2 = np.array([exp[0] for exp in group2])
        
        # Use simple linear separation based on centroids
        centroid1 = np.mean(states1, axis=0)
        centroid2 = np.mean(states2, axis=0)
        
        # Normal vector points from centroid1 to centroid2
        normal = centroid2 - centroid1
        if np.linalg.norm(normal) < 1e-6:
            return None
        
        normal = normal / np.linalg.norm(normal)
        
        # Hyperplane passes through midpoint
        midpoint = (centroid1 + centroid2) / 2
        offset = np.dot(normal, midpoint)
        
        # Check if this actually separates the groups
        signs1 = np.sign(np.dot(states1, normal) - offset)
        signs2 = np.sign(np.dot(states2, normal) - offset)
        
        if np.all(signs1 <= 0) and np.all(signs2 >= 0):
            return (normal, offset)
        elif np.all(signs1 >= 0) and np.all(signs2 <= 0):
            return (-normal, -offset)
        
        return None
    
    def _split_rule_with_hyperplane(self, 
                                  original_rule: Rule,
                                  hyperplane: Tuple[np.ndarray, float],
                                  group1: List[Tuple],
                                  group2: List[Tuple]):
        """Split rule into two rules using hyperplane"""
        normal, offset = hyperplane
        
        # Create AABI for group1 (keep original rule)
        states1 = np.array([exp[0] for exp in group1])
        effects1 = np.array([exp[2] for exp in group1])
        
        aabi1 = AABI(
            lower_bounds=np.min(states1, axis=0) - 0.01,
            upper_bounds=np.max(states1, axis=0) + 0.01
        )
        
        # Update original rule
        original_rule.state_condition = aabi1
        original_rule.effect = np.mean(effects1, axis=0)
        
        # Create new rule for group2
        states2 = np.array([exp[0] for exp in group2])
        effects2 = np.array([exp[2] for exp in group2])
        
        aabi2 = AABI(
            lower_bounds=np.min(states2, axis=0) - 0.01,
            upper_bounds=np.max(states2, axis=0) + 0.01
        )
        
        new_rule = Rule(
            state_condition=aabi2,
            action_condition=original_rule.action_condition,
            effect=np.mean(effects2, axis=0),
            confidence=1.0
        )
        
        self.world_model.add_rule(new_rule)
    
    def get_learning_statistics(self) -> dict:
        """Get statistics about the learning process"""
        return {
            "total_experiences": len(self.experiences),
            "num_rules": len(self.world_model.rules),
            "avg_rule_confidence": np.mean([r.confidence for r in self.world_model.rules]) if self.world_model.rules else 0.0
        }