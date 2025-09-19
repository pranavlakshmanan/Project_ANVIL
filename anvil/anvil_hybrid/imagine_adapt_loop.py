"""
Imagine & Adapt Loop for ANVIL
Implements the core cycle: dream → execute → detect discrepancy → adapt rules → re-dream
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from collections import deque
import time


class ImagineAdaptLoop:
    """
    Core ANVIL loop combining COSMOS imagination with WorldCloner adaptation
    """
    
    def __init__(self,
                 cosmos_model,  # ModularTransitionModel
                 worldcloner_components: Dict,  # Contains world_model, rule_learner, novelty_detector, imagination_adapter
                 hybrid_rule_engine,  # HybridRuleEngine
                 hypothesis_testing_threshold: float = 0.1,
                 max_adapt_cycles: int = 5,
                 imagination_horizon: int = 3):
        
        self.cosmos_model = cosmos_model
        self.worldcloner_world_model = worldcloner_components['world_model']
        self.worldcloner_rule_learner = worldcloner_components['rule_learner']
        self.worldcloner_novelty_detector = worldcloner_components['novelty_detector']
        self.worldcloner_imagination_adapter = worldcloner_components['imagination_adapter']
        self.hybrid_rule_engine = hybrid_rule_engine
        
        self.hypothesis_testing_threshold = hypothesis_testing_threshold
        self.max_adapt_cycles = max_adapt_cycles
        self.imagination_horizon = imagination_horizon
        
        # State tracking
        self.current_cycle = 0
        self.adaptation_active = False
        self.last_discrepancy = None
        
        # Experience buffers
        self.dream_experiences = deque(maxlen=1000)
        self.reality_experiences = deque(maxlen=1000)
        self.discrepancy_log = deque(maxlen=100)
        
        # Performance metrics
        self.metrics = {
            'total_cycles': 0,
            'successful_adaptations': 0,
            'dream_accuracy': deque(maxlen=100),
            'adaptation_efficiency': deque(maxlen=100),
            'cycle_times': deque(maxlen=100)
        }
    
    def step(self, 
             observation: np.ndarray,
             action: int,
             next_observation: np.ndarray,
             reward: float,
             done: bool,
             symbolic_attributes: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Execute one step of the imagine-adapt loop
        
        Args:
            observation: Current observation/state
            action: Action taken
            next_observation: Resulting observation/state
            reward: Reward received
            done: Whether episode is done
            symbolic_attributes: Symbolic description of current state
            
        Returns:
            Dictionary with step results and metrics
        """
        cycle_start_time = time.time()
        
        # Step 1: Dream (COSMOS prediction)
        dream_result = self._dream_step(observation, action)
        
        # Step 2: Execute (record actual outcome)
        reality_result = self._execute_step(observation, action, next_observation, reward, done, symbolic_attributes)
        
        # Step 3: Detect Discrepancy
        discrepancy_result = self._detect_discrepancy_step(dream_result, reality_result)
        
        # Step 4: Adapt Rules (if discrepancy detected)
        adaptation_result = None
        if discrepancy_result['discrepancy_detected']:
            adaptation_result = self._adapt_rules_step(dream_result, reality_result, discrepancy_result)
        
        # Step 5: Re-dream (validate adaptation)
        re_dream_result = None
        if adaptation_result is not None:
            re_dream_result = self._re_dream_step(observation, action, adaptation_result)
        
        # Update metrics
        cycle_time = time.time() - cycle_start_time
        self.metrics['cycle_times'].append(cycle_time)
        self.metrics['total_cycles'] += 1
        
        if discrepancy_result['discrepancy_detected']:
            dream_accuracy = 1.0 - discrepancy_result['discrepancy_magnitude']
            self.metrics['dream_accuracy'].append(dream_accuracy)
        
        # Compile results
        step_result = {
            'dream_result': dream_result,
            'reality_result': reality_result,
            'discrepancy_result': discrepancy_result,
            'adaptation_result': adaptation_result,
            're_dream_result': re_dream_result,
            'cycle_time': cycle_time,
            'adaptation_active': self.adaptation_active
        }
        
        return step_result
    
    def _dream_step(self, observation: np.ndarray, action: int) -> Dict[str, Any]:
        """
        Step 1: Generate prediction using COSMOS model
        """
        # Convert observation to tensor format if needed
        if len(observation.shape) == 3:  # Add batch dimension
            obs_tensor = observation[np.newaxis, ...]
        else:
            obs_tensor = observation
        
        # Get COSMOS prediction
        try:
            predicted_next_frame = self.cosmos_model.predict_next_frame(obs_tensor, np.array([action]))
            predicted_slots = self.cosmos_model.get_slot_dynamics(obs_tensor, np.array([action]))
            
            dream_result = {
                'predicted_observation': predicted_next_frame[0] if len(predicted_next_frame.shape) == 4 else predicted_next_frame,
                'predicted_slots': predicted_slots['predicted_next_slots'][0],
                'current_slots': predicted_slots['current_slots'][0],
                'rule_weights': predicted_slots.get('rule_weights'),
                'confidence': np.mean(predicted_slots.get('rule_applicabilities', [0.5])),
                'method': 'cosmos'
            }
            
        except Exception as e:
            # Fallback to WorldCloner prediction
            state_vector = self._observation_to_state_vector(observation)
            predicted_state, confidence = self.worldcloner_world_model.predict(state_vector, action)
            
            dream_result = {
                'predicted_observation': observation,  # Placeholder
                'predicted_state': predicted_state,
                'confidence': confidence,
                'method': 'worldcloner_fallback',
                'error': str(e)
            }
        
        # Store dream experience
        dream_experience = {
            'observation': observation.copy(),
            'action': action,
            'predicted': dream_result,
            'timestamp': time.time()
        }
        self.dream_experiences.append(dream_experience)
        
        return dream_result
    
    def _execute_step(self, 
                     observation: np.ndarray,
                     action: int,
                     next_observation: np.ndarray,
                     reward: float,
                     done: bool,
                     symbolic_attributes: Optional[Dict[str, str]]) -> Dict[str, Any]:
        """
        Step 2: Record actual execution results
        """
        # Convert to state vectors for WorldCloner
        state_vector = self._observation_to_state_vector(observation)
        next_state_vector = self._observation_to_state_vector(next_observation)
        
        reality_result = {
            'observation': observation.copy(),
            'next_observation': next_observation.copy(),
            'state_vector': state_vector,
            'next_state_vector': next_state_vector,
            'action': action,
            'reward': reward,
            'done': done,
            'symbolic_attributes': symbolic_attributes
        }
        
        # Store reality experience
        reality_experience = {
            'observation': observation.copy(),
            'action': action,
            'next_observation': next_observation.copy(),
            'reward': reward,
            'done': done,
            'symbolic_attributes': symbolic_attributes,
            'timestamp': time.time()
        }
        self.reality_experiences.append(reality_experience)
        
        # Add to WorldCloner imagination adapter
        self.worldcloner_imagination_adapter.add_real_experience(
            state_vector, action, reward, next_state_vector, done
        )
        
        return reality_result
    
    def _detect_discrepancy_step(self, dream_result: Dict, reality_result: Dict) -> Dict[str, Any]:
        """
        Step 3: Detect discrepancy between dream and reality
        """
        discrepancy_detected = False
        discrepancy_magnitude = 0.0
        discrepancy_type = None
        
        # Visual discrepancy (if COSMOS prediction available)
        if 'predicted_observation' in dream_result and dream_result['method'] == 'cosmos':
            predicted_obs = dream_result['predicted_observation']
            actual_obs = reality_result['next_observation']
            
            if predicted_obs.shape == actual_obs.shape:
                visual_error = np.mean(np.abs(predicted_obs - actual_obs))
                if visual_error > self.hypothesis_testing_threshold:
                    discrepancy_detected = True
                    discrepancy_magnitude = visual_error
                    discrepancy_type = 'visual'
        
        # State-level discrepancy (WorldCloner)
        if 'predicted_state' in dream_result:
            predicted_state = dream_result['predicted_state']
            actual_state = reality_result['next_state_vector']
            
            state_error = np.linalg.norm(predicted_state - actual_state)
            if state_error > self.hypothesis_testing_threshold:
                discrepancy_detected = True
                discrepancy_magnitude = max(discrepancy_magnitude, state_error)
                discrepancy_type = 'state' if discrepancy_type is None else 'both'
        
        # Check WorldCloner novelty detection
        if hasattr(self.worldcloner_novelty_detector, 'check_prediction'):
            state_vector = reality_result['state_vector']
            next_state_vector = reality_result['next_state_vector']
            action = reality_result['action']
            
            predicted_state = dream_result.get('predicted_state', state_vector)
            confidence = dream_result.get('confidence', 0.5)
            
            accurate, novelty_detected = self.worldcloner_novelty_detector.check_prediction(
                state_vector, action, predicted_state, next_state_vector, confidence
            )
            
            if novelty_detected:
                discrepancy_detected = True
                discrepancy_type = 'novelty'
        
        discrepancy_result = {
            'discrepancy_detected': discrepancy_detected,
            'discrepancy_magnitude': discrepancy_magnitude,
            'discrepancy_type': discrepancy_type,
            'hypothesis_testing_threshold': self.hypothesis_testing_threshold
        }
        
        if discrepancy_detected:
            self.discrepancy_log.append({
                'discrepancy_result': discrepancy_result,
                'dream_result': dream_result,
                'reality_result': reality_result,
                'timestamp': time.time()
            })
            self.last_discrepancy = discrepancy_result
        
        return discrepancy_result
    
    def _adapt_rules_step(self, 
                         dream_result: Dict,
                         reality_result: Dict,
                         discrepancy_result: Dict) -> Dict[str, Any]:
        """
        Step 4: Adapt rules based on detected discrepancy
        """
        self.adaptation_active = True
        adaptation_start_time = time.time()
        
        # Extract relevant information
        state_vector = reality_result['state_vector']
        action = reality_result['action']
        next_state_vector = reality_result['next_state_vector']
        symbolic_attributes = reality_result.get('symbolic_attributes')
        
        # Learn from experience using WorldCloner rule learning
        rule_action = self.worldcloner_rule_learner.learn_from_experience(
            state_vector, action, next_state_vector
        )
        
        # Create hybrid rule if symbolic attributes available
        hybrid_rule_created = False
        if symbolic_attributes:
            try:
                effect = next_state_vector - state_vector
                hybrid_rule = self.hybrid_rule_engine.create_hybrid_rule(
                    state_vector, symbolic_attributes, action, effect
                )
                self.hybrid_rule_engine.add_rule(hybrid_rule)
                hybrid_rule_created = True
            except Exception as e:
                print(f"Failed to create hybrid rule: {e}")
        
        # Perform imagination-based adaptation
        imagination_stats = None
        if self.worldcloner_imagination_adapter.should_use_imagination():
            try:
                def dummy_policy_update(batch_data):
                    # Placeholder policy update function
                    pass
                
                imagination_stats = self.worldcloner_imagination_adapter.adapt_policy_with_imagination(
                    dummy_policy_update, num_imagination_batches=3, batch_size=16
                )
            except Exception as e:
                print(f"Imagination adaptation failed: {e}")
        
        adaptation_time = time.time() - adaptation_start_time
        
        adaptation_result = {
            'rule_action': rule_action,
            'hybrid_rule_created': hybrid_rule_created,
            'imagination_stats': imagination_stats,
            'adaptation_time': adaptation_time,
            'worldcloner_stats': self.worldcloner_world_model.get_rule_statistics(),
            'hybrid_stats': self.hybrid_rule_engine.get_rule_statistics()
        }
        
        # Update adaptation efficiency metric
        self.metrics['adaptation_efficiency'].append(1.0 / (1.0 + adaptation_time))
        if rule_action != "no_change":
            self.metrics['successful_adaptations'] += 1
        
        return adaptation_result
    
    def _re_dream_step(self, 
                      observation: np.ndarray,
                      action: int,
                      adaptation_result: Dict) -> Dict[str, Any]:
        """
        Step 5: Re-dream to validate adaptation
        """
        # Generate new prediction with updated models
        new_dream_result = self._dream_step(observation, action)
        
        # Compare with original dream
        original_confidence = getattr(self, '_original_dream_confidence', 0.5)
        new_confidence = new_dream_result.get('confidence', 0.5)
        
        confidence_improvement = new_confidence - original_confidence
        
        re_dream_result = {
            'new_prediction': new_dream_result,
            'confidence_improvement': confidence_improvement,
            'adaptation_validated': confidence_improvement > 0.1
        }
        
        # Reset adaptation state if validated
        if re_dream_result['adaptation_validated']:
            self.adaptation_active = False
        
        return re_dream_result
    
    def _observation_to_state_vector(self, observation: np.ndarray) -> np.ndarray:
        """Convert observation to state vector for WorldCloner"""
        # Simple flattening - in practice this would be more sophisticated
        if len(observation.shape) > 1:
            return observation.flatten()
        return observation
    
    def get_cycle_metrics(self) -> Dict[str, Any]:
        """Get comprehensive metrics about the imagine-adapt cycles"""
        metrics = {
            'total_cycles': self.metrics['total_cycles'],
            'successful_adaptations': self.metrics['successful_adaptations'],
            'adaptation_rate': self.metrics['successful_adaptations'] / max(1, self.metrics['total_cycles']),
            'current_cycle': self.current_cycle,
            'adaptation_active': self.adaptation_active
        }
        
        # Average metrics
        if self.metrics['dream_accuracy']:
            metrics['avg_dream_accuracy'] = np.mean(self.metrics['dream_accuracy'])
            metrics['dream_accuracy_trend'] = np.mean(list(self.metrics['dream_accuracy'])[-10:])
        
        if self.metrics['adaptation_efficiency']:
            metrics['avg_adaptation_efficiency'] = np.mean(self.metrics['adaptation_efficiency'])
        
        if self.metrics['cycle_times']:
            metrics['avg_cycle_time'] = np.mean(self.metrics['cycle_times'])
        
        # Recent discrepancies
        metrics['recent_discrepancies'] = len(self.discrepancy_log)
        metrics['last_discrepancy'] = self.last_discrepancy
        
        return metrics
    
    def reset_adaptation_state(self):
        """Reset the adaptation state (e.g., between episodes)"""
        self.adaptation_active = False
        self.current_cycle = 0
        self.last_discrepancy = None
        print("Reset ANVIL adaptation state")
    
    def set_hypothesis_testing_threshold(self, threshold: float):
        """Update the threshold for discrepancy detection"""
        self.hypothesis_testing_threshold = threshold
        print(f"Updated hypothesis testing threshold to {threshold}")