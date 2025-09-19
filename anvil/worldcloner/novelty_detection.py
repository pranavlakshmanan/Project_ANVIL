"""
Novelty Detection System for WorldCloner
Tracks prediction failures and switches between exploitation and adaptation modes
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque, defaultdict
from enum import Enum

from .symbolic_world_model import SymbolicWorldModel


class AdaptationMode(Enum):
    EXPLOITATION = "exploitation"
    ADAPTATION = "adaptation"


class NoveltyDetector:
    """
    Detects novelty based on consecutive prediction failures
    Manages switching between exploitation and adaptation modes
    """
    
    def __init__(self,
                 world_model: SymbolicWorldModel,
                 novelty_threshold: int = 2,
                 prediction_tolerance: float = 0.1,
                 confidence_threshold: float = 0.5,
                 adaptation_window: int = 100):
        
        self.world_model = world_model
        self.novelty_threshold = novelty_threshold
        self.prediction_tolerance = prediction_tolerance
        self.confidence_threshold = confidence_threshold
        self.adaptation_window = adaptation_window
        
        # Track prediction failures
        self.consecutive_failures = 0
        self.failure_history = deque(maxlen=1000)
        self.state_failure_counts = defaultdict(int)
        
        # Mode management
        self.current_mode = AdaptationMode.EXPLOITATION
        self.steps_in_adaptation = 0
        self.novelty_detected_step = None
        
        # Statistics
        self.total_predictions = 0
        self.total_failures = 0
        self.novelty_episodes = 0
        self.last_novelty_detection = None
        
    def check_prediction(self, 
                        state: np.ndarray,
                        action: int,
                        predicted_next_state: np.ndarray,
                        actual_next_state: np.ndarray,
                        prediction_confidence: float) -> Tuple[bool, bool]:
        """
        Check if prediction was accurate and detect novelty
        
        Returns:
            - prediction_accurate: bool
            - novelty_detected: bool
        """
        self.total_predictions += 1
        
        # Check prediction accuracy
        prediction_error = np.linalg.norm(predicted_next_state - actual_next_state)
        prediction_accurate = (prediction_error < self.prediction_tolerance and 
                             prediction_confidence > self.confidence_threshold)
        
        # Update failure tracking
        if prediction_accurate:
            self.consecutive_failures = 0
        else:
            self.consecutive_failures += 1
            self.total_failures += 1
            
            # Track state-specific failures
            state_key = self._state_to_key(state)
            self.state_failure_counts[state_key] += 1
            
            # Record failure
            failure_record = {
                'step': self.total_predictions,
                'state': state.copy(),
                'action': action,
                'predicted': predicted_next_state.copy(),
                'actual': actual_next_state.copy(),
                'error': prediction_error,
                'confidence': prediction_confidence
            }
            self.failure_history.append(failure_record)
        
        # Check for novelty detection
        novelty_detected = self._detect_novelty()
        
        if novelty_detected and self.current_mode == AdaptationMode.EXPLOITATION:
            self._enter_adaptation_mode()
        
        # Update adaptation mode
        self._update_adaptation_mode()
        
        return prediction_accurate, novelty_detected
    
    def _detect_novelty(self) -> bool:
        """
        Detect novelty based on consecutive failures threshold
        """
        if self.consecutive_failures >= self.novelty_threshold:
            return True
            
        # Additional novelty signals
        # Check for systematic failures in specific state regions
        if len(self.failure_history) >= 10:
            recent_failures = list(self.failure_history)[-10:]
            avg_error = np.mean([f['error'] for f in recent_failures])
            
            # High average error indicates potential novelty
            if avg_error > self.prediction_tolerance * 3:
                return True
        
        return False
    
    def _enter_adaptation_mode(self):
        """Switch to adaptation mode when novelty is detected"""
        self.current_mode = AdaptationMode.ADAPTATION
        self.steps_in_adaptation = 0
        self.novelty_detected_step = self.total_predictions
        self.novelty_episodes += 1
        self.last_novelty_detection = {
            'step': self.total_predictions,
            'consecutive_failures': self.consecutive_failures,
            'recent_errors': [f['error'] for f in list(self.failure_history)[-5:]]
        }
        
        print(f"NOVELTY DETECTED at step {self.total_predictions}! "
              f"Switching to adaptation mode. "
              f"Consecutive failures: {self.consecutive_failures}")
    
    def _update_adaptation_mode(self):
        """Update adaptation mode state"""
        if self.current_mode == AdaptationMode.ADAPTATION:
            self.steps_in_adaptation += 1
            
            # Check if we should exit adaptation mode
            if self._should_exit_adaptation():
                self._exit_adaptation_mode()
    
    def _should_exit_adaptation(self) -> bool:
        """
        Determine if we should exit adaptation mode
        Based on improved prediction accuracy or timeout
        """
        # Exit after fixed window
        if self.steps_in_adaptation >= self.adaptation_window:
            return True
        
        # Exit if predictions have improved significantly
        if self.consecutive_failures == 0 and self.steps_in_adaptation > 10:
            # Check recent prediction accuracy
            if len(self.failure_history) >= 5:
                recent_errors = [f['error'] for f in list(self.failure_history)[-5:]]
                if np.mean(recent_errors) < self.prediction_tolerance:
                    return True
        
        return False
    
    def _exit_adaptation_mode(self):
        """Switch back to exploitation mode"""
        self.current_mode = AdaptationMode.EXPLOITATION
        print(f"Exiting adaptation mode after {self.steps_in_adaptation} steps. "
              f"Returning to exploitation mode.")
        
        # Reset failure counters
        self.consecutive_failures = 0
    
    def _state_to_key(self, state: np.ndarray) -> Tuple:
        """Convert state to hashable key for tracking"""
        # Discretize continuous states for counting
        discretized = np.round(state, decimals=2)
        return tuple(discretized)
    
    def get_novelty_statistics(self) -> Dict:
        """Get comprehensive novelty detection statistics"""
        failure_rate = self.total_failures / max(1, self.total_predictions)
        
        stats = {
            'current_mode': self.current_mode.value,
            'total_predictions': self.total_predictions,
            'total_failures': self.total_failures,
            'failure_rate': failure_rate,
            'consecutive_failures': self.consecutive_failures,
            'novelty_episodes': self.novelty_episodes,
            'steps_in_current_mode': self.steps_in_adaptation if self.current_mode == AdaptationMode.ADAPTATION else None,
            'last_novelty_step': self.novelty_detected_step
        }
        
        # Add recent failure analysis
        if self.failure_history:
            recent_failures = list(self.failure_history)[-10:]
            stats.update({
                'recent_avg_error': np.mean([f['error'] for f in recent_failures]),
                'recent_avg_confidence': np.mean([f['confidence'] for f in recent_failures]),
                'recent_failure_count': len(recent_failures)
            })
        
        # Add state-specific failure analysis
        if self.state_failure_counts:
            most_problematic_states = sorted(
                self.state_failure_counts.items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]
            stats['most_problematic_states'] = most_problematic_states
        
        return stats
    
    def is_in_adaptation_mode(self) -> bool:
        """Check if currently in adaptation mode"""
        return self.current_mode == AdaptationMode.ADAPTATION
    
    def force_adaptation_mode(self, reason: str = "manual"):
        """Manually force adaptation mode"""
        print(f"Forcing adaptation mode: {reason}")
        self._enter_adaptation_mode()
    
    def reset_novelty_detection(self):
        """Reset novelty detection state"""
        self.consecutive_failures = 0
        self.current_mode = AdaptationMode.EXPLOITATION
        self.steps_in_adaptation = 0
        self.novelty_detected_step = None
        print("Novelty detection state reset")
    
    def get_failure_patterns(self) -> Dict:
        """Analyze failure patterns for debugging"""
        if not self.failure_history:
            return {}
        
        failures = list(self.failure_history)
        
        # Analyze error distribution
        errors = [f['error'] for f in failures]
        confidences = [f['confidence'] for f in failures]
        
        # Analyze temporal patterns
        failure_steps = [f['step'] for f in failures]
        if len(failure_steps) > 1:
            step_diffs = np.diff(failure_steps)
            avg_failure_interval = np.mean(step_diffs)
        else:
            avg_failure_interval = None
        
        # Analyze action patterns
        action_failures = defaultdict(int)
        for f in failures:
            action_failures[f['action']] += 1
        
        return {
            'total_failures': len(failures),
            'error_stats': {
                'mean': np.mean(errors),
                'std': np.std(errors),
                'min': np.min(errors),
                'max': np.max(errors)
            },
            'confidence_stats': {
                'mean': np.mean(confidences),
                'std': np.std(confidences),
                'min': np.min(confidences),
                'max': np.max(confidences)
            },
            'temporal_patterns': {
                'avg_failure_interval': avg_failure_interval,
                'total_span': failure_steps[-1] - failure_steps[0] if len(failure_steps) > 1 else 0
            },
            'action_failure_counts': dict(action_failures)
        }