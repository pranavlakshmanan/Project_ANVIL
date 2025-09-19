"""
Imagination-Based Policy Adaptation for WorldCloner
Implements Algorithm 2 from the WorldCloner paper
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
import random

from .symbolic_world_model import SymbolicWorldModel
from .novelty_detection import NoveltyDetector, AdaptationMode


class Experience:
    """Experience tuple for replay buffer"""
    def __init__(self, state, action, reward, next_state, done, is_imagined=False):
        self.state = state
        self.action = action  
        self.reward = reward
        self.next_state = next_state
        self.done = done
        self.is_imagined = is_imagined


class ImaginationAdapter:
    """
    Implements imagination-based policy adaptation using symbolic world model
    Generates imagined experiences and mixes them with real experiences
    """
    
    def __init__(self,
                 world_model: SymbolicWorldModel,
                 novelty_detector: NoveltyDetector,
                 imagination_horizon: int = 5,
                 mixing_ratio: float = 0.5,
                 replay_buffer_size: int = 10000,
                 min_real_experiences: int = 100):
        
        self.world_model = world_model
        self.novelty_detector = novelty_detector
        self.imagination_horizon = imagination_horizon
        self.mixing_ratio = mixing_ratio
        self.min_real_experiences = min_real_experiences
        
        # Experience buffers
        self.real_buffer = deque(maxlen=replay_buffer_size)
        self.imagined_buffer = deque(maxlen=replay_buffer_size)
        
        # Statistics
        self.total_imagined_experiences = 0
        self.imagination_accuracy = deque(maxlen=1000)
        self.adaptation_episodes = 0
        
    def add_real_experience(self, 
                           state: np.ndarray,
                           action: int,
                           reward: float,
                           next_state: np.ndarray,
                           done: bool):
        """Add real experience to buffer"""
        experience = Experience(
            state=state.copy(),
            action=action,
            reward=reward,
            next_state=next_state.copy(),
            done=done,
            is_imagined=False
        )
        self.real_buffer.append(experience)
    
    def should_use_imagination(self) -> bool:
        """
        Determine if imagination should be used
        Based on adaptation mode and sufficient real experiences
        """
        return (self.novelty_detector.is_in_adaptation_mode() and
                len(self.real_buffer) >= self.min_real_experiences)
    
    def generate_imagined_experiences(self, 
                                    num_experiences: int,
                                    reward_function: Optional[callable] = None) -> List[Experience]:
        """
        Generate imagined experiences using symbolic world model
        Algorithm 2 implementation
        """
        if not self.should_use_imagination():
            return []
        
        imagined_experiences = []
        
        for _ in range(num_experiences):
            # Sample initial state from real experiences
            real_exp = random.choice(list(self.real_buffer))
            current_state = real_exp.state.copy()
            
            # Generate imagination trajectory
            trajectory = self._generate_imagination_trajectory(
                current_state, reward_function
            )
            
            imagined_experiences.extend(trajectory)
        
        # Add to imagined buffer
        for exp in imagined_experiences:
            self.imagined_buffer.append(exp)
        
        self.total_imagined_experiences += len(imagined_experiences)
        return imagined_experiences
    
    def _generate_imagination_trajectory(self,
                                       initial_state: np.ndarray,
                                       reward_function: Optional[callable] = None) -> List[Experience]:
        """Generate single imagination trajectory using world model"""
        trajectory = []
        current_state = initial_state.copy()
        
        for step in range(self.imagination_horizon):
            # Sample action (could be random or from policy)
            action = self._sample_action(current_state)
            
            # Predict next state using world model
            predicted_next_state, confidence = self.world_model.predict(current_state, action)
            
            # Skip if prediction confidence is too low
            if confidence < 0.3:
                break
            
            # Compute reward (use provided function or default)
            if reward_function:
                reward = reward_function(current_state, action, predicted_next_state)
            else:
                reward = self._default_reward_function(current_state, action, predicted_next_state)
            
            # Determine if episode should end
            done = self._is_terminal_state(predicted_next_state) or step == self.imagination_horizon - 1
            
            # Create imagined experience
            exp = Experience(
                state=current_state.copy(),
                action=action,
                reward=reward,
                next_state=predicted_next_state.copy(),
                done=done,
                is_imagined=True
            )
            
            trajectory.append(exp)
            
            if done:
                break
                
            current_state = predicted_next_state
        
        return trajectory
    
    def _sample_action(self, state: np.ndarray) -> int:
        """Sample action for imagination (random for now, could use policy)"""
        return random.randint(0, self.world_model.action_dim - 1)
    
    def _default_reward_function(self, 
                                state: np.ndarray, 
                                action: int, 
                                next_state: np.ndarray) -> float:
        """Default reward function for imagination"""
        # Simple reward based on state change magnitude
        change_magnitude = np.linalg.norm(next_state - state)
        return -0.1 - 0.01 * change_magnitude  # Small negative reward
    
    def _is_terminal_state(self, state: np.ndarray) -> bool:
        """Check if state is terminal (environment-specific)"""
        # Default implementation - override for specific environments
        return False
    
    def get_mixed_batch(self, batch_size: int) -> List[Experience]:
        """
        Get mixed batch of real and imagined experiences
        Implements mixing strategy from Algorithm 2
        """
        if not self.should_use_imagination() or len(self.imagined_buffer) == 0:
            # Return only real experiences
            return self._sample_from_buffer(self.real_buffer, batch_size)
        
        # Calculate split based on mixing ratio
        num_real = int(batch_size * (1 - self.mixing_ratio))
        num_imagined = batch_size - num_real
        
        # Sample experiences
        real_experiences = self._sample_from_buffer(self.real_buffer, num_real)
        imagined_experiences = self._sample_from_buffer(self.imagined_buffer, num_imagined)
        
        # Combine and shuffle
        mixed_batch = real_experiences + imagined_experiences
        random.shuffle(mixed_batch)
        
        return mixed_batch
    
    def _sample_from_buffer(self, buffer: deque, num_samples: int) -> List[Experience]:
        """Sample experiences from buffer"""
        if len(buffer) == 0:
            return []
        
        num_samples = min(num_samples, len(buffer))
        return random.sample(list(buffer), num_samples)
    
    def update_imagination_accuracy(self, 
                                  imagined_experience: Experience,
                                  actual_next_state: np.ndarray):
        """Update accuracy of imagination predictions"""
        if imagined_experience.is_imagined:
            error = np.linalg.norm(imagined_experience.next_state - actual_next_state)
            accuracy = 1.0 / (1.0 + error)  # Convert error to accuracy score
            self.imagination_accuracy.append(accuracy)
    
    def adapt_policy_with_imagination(self, 
                                    policy_update_function: callable,
                                    num_imagination_batches: int = 10,
                                    batch_size: int = 32) -> Dict[str, Any]:
        """
        Perform policy adaptation using mixed real/imagined experiences
        """
        if not self.should_use_imagination():
            return {"status": "no_adaptation", "reason": "not_in_adaptation_mode"}
        
        adaptation_stats = {
            "real_experiences_used": 0,
            "imagined_experiences_used": 0,
            "total_batches": 0,
            "avg_imagination_accuracy": 0.0
        }
        
        # Generate fresh imagined experiences
        self.generate_imagined_experiences(
            num_experiences=batch_size * num_imagination_batches
        )
        
        # Perform policy updates with mixed batches
        for batch_idx in range(num_imagination_batches):
            mixed_batch = self.get_mixed_batch(batch_size)
            
            if len(mixed_batch) < batch_size:
                continue
            
            # Count experience types
            real_count = sum(1 for exp in mixed_batch if not exp.is_imagined)
            imagined_count = len(mixed_batch) - real_count
            
            adaptation_stats["real_experiences_used"] += real_count
            adaptation_stats["imagined_experiences_used"] += imagined_count
            adaptation_stats["total_batches"] += 1
            
            # Update policy using mixed batch
            batch_data = self._convert_batch_to_arrays(mixed_batch)
            policy_update_function(batch_data)
        
        # Update statistics
        if self.imagination_accuracy:
            adaptation_stats["avg_imagination_accuracy"] = np.mean(self.imagination_accuracy)
        
        self.adaptation_episodes += 1
        
        return adaptation_stats
    
    def _convert_batch_to_arrays(self, batch: List[Experience]) -> Dict[str, np.ndarray]:
        """Convert batch of experiences to arrays for policy update"""
        states = np.array([exp.state for exp in batch])
        actions = np.array([exp.action for exp in batch])
        rewards = np.array([exp.reward for exp in batch])
        next_states = np.array([exp.next_state for exp in batch])
        dones = np.array([exp.done for exp in batch])
        is_imagined = np.array([exp.is_imagined for exp in batch])
        
        return {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "next_states": next_states,
            "dones": dones,
            "is_imagined": is_imagined
        }
    
    def get_adaptation_statistics(self) -> Dict[str, Any]:
        """Get comprehensive adaptation statistics"""
        return {
            "total_real_experiences": len(self.real_buffer),
            "total_imagined_experiences": len(self.imagined_buffer),
            "total_generated_imagined": self.total_imagined_experiences,
            "adaptation_episodes": self.adaptation_episodes,
            "current_mixing_ratio": self.mixing_ratio,
            "imagination_horizon": self.imagination_horizon,
            "avg_imagination_accuracy": np.mean(self.imagination_accuracy) if self.imagination_accuracy else 0.0,
            "imagination_accuracy_std": np.std(self.imagination_accuracy) if self.imagination_accuracy else 0.0,
            "using_imagination": self.should_use_imagination()
        }
    
    def clear_imagined_experiences(self):
        """Clear imagined experience buffer"""
        self.imagined_buffer.clear()
        print("Cleared imagined experience buffer")
    
    def set_mixing_ratio(self, ratio: float):
        """Update mixing ratio between real and imagined experiences"""
        self.mixing_ratio = max(0.0, min(1.0, ratio))
        print(f"Updated mixing ratio to {self.mixing_ratio}")
    
    def set_imagination_horizon(self, horizon: int):
        """Update imagination horizon"""
        self.imagination_horizon = max(1, horizon)
        print(f"Updated imagination horizon to {self.imagination_horizon}")