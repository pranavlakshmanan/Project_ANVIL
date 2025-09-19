"""
Novelty Injection System for ANVIL Testing
Implements different types of novelty for systematic evaluation
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from enum import Enum
import random


class NoveltyType(Enum):
    """Types of novelty as described in WorldCloner paper"""
    DELTA = "delta"          # Object property changes (e.g., key color)
    SHORTCUT = "shortcut"    # Previously blocked paths become available
    BARRIER = "barrier"      # Previously safe areas become dangerous
    OBJECT_BEHAVIOR = "object_behavior"  # Object interaction rules change
    PHYSICS = "physics"      # Physical dynamics change
    REWARD = "reward"        # Reward structure changes


class NoveltyEvent:
    """Represents a single novelty event"""
    
    def __init__(self,
                 novelty_type: NoveltyType,
                 trigger_step: int,
                 description: str,
                 modification_func: Callable,
                 duration: Optional[int] = None,
                 revert_func: Optional[Callable] = None):
        
        self.novelty_type = novelty_type
        self.trigger_step = trigger_step
        self.description = description
        self.modification_func = modification_func
        self.duration = duration
        self.revert_func = revert_func
        
        # State tracking
        self.active = False
        self.triggered = False
        self.steps_active = 0
    
    def should_trigger(self, current_step: int) -> bool:
        """Check if novelty should be triggered"""
        return current_step >= self.trigger_step and not self.triggered
    
    def should_revert(self, current_step: int) -> bool:
        """Check if novelty should be reverted"""
        if not self.active or self.duration is None:
            return False
        return self.steps_active >= self.duration
    
    def trigger(self, env) -> bool:
        """Trigger the novelty event"""
        try:
            self.modification_func(env)
            self.active = True
            self.triggered = True
            self.steps_active = 0
            return True
        except Exception as e:
            print(f"Failed to trigger novelty {self.description}: {e}")
            return False
    
    def revert(self, env) -> bool:
        """Revert the novelty event"""
        if self.revert_func is None:
            return False
        
        try:
            self.revert_func(env)
            self.active = False
            return True
        except Exception as e:
            print(f"Failed to revert novelty {self.description}: {e}")
            return False
    
    def step(self):
        """Update novelty state"""
        if self.active:
            self.steps_active += 1


class NoveltyInjector:
    """
    Main novelty injection system for systematic testing
    """
    
    def __init__(self, 
                 random_seed: Optional[int] = None):
        
        self.random_seed = random_seed
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
        
        # Novelty events
        self.planned_novelties: List[NoveltyEvent] = []
        self.active_novelties: List[NoveltyEvent] = []
        self.completed_novelties: List[NoveltyEvent] = []
        
        # State tracking
        self.current_step = 0
        self.novelty_log = []
        
        # Pre-defined novelty templates
        self._initialize_novelty_templates()
    
    def _initialize_novelty_templates(self):
        """Initialize common novelty patterns"""
        self.novelty_templates = {
            'key_color_change': self._create_key_color_change_template,
            'door_lock_change': self._create_door_lock_change_template,
            'lava_traversal': self._create_lava_traversal_template,
            'goal_location_change': self._create_goal_location_change_template,
            'wall_removal': self._create_wall_removal_template,
            'reward_sign_flip': self._create_reward_sign_flip_template
        }
    
    def add_novelty_event(self, novelty_event: NoveltyEvent):
        """Add a novelty event to the schedule"""
        self.planned_novelties.append(novelty_event)
        self.planned_novelties.sort(key=lambda x: x.trigger_step)
    
    def add_novelty_from_template(self, 
                                template_name: str,
                                trigger_step: int,
                                **kwargs) -> bool:
        """Add novelty from predefined template"""
        if template_name not in self.novelty_templates:
            print(f"Unknown novelty template: {template_name}")
            return False
        
        try:
            novelty_event = self.novelty_templates[template_name](trigger_step, **kwargs)
            self.add_novelty_event(novelty_event)
            return True
        except Exception as e:
            print(f"Failed to create novelty from template {template_name}: {e}")
            return False
    
    def step(self, env) -> Dict[str, Any]:
        """Step the novelty injector"""
        self.current_step += 1
        
        step_info = {
            'step': self.current_step,
            'novelties_triggered': [],
            'novelties_reverted': [],
            'active_novelties': len(self.active_novelties)
        }
        
        # Check for new novelties to trigger
        novelties_to_trigger = []
        for novelty in self.planned_novelties:
            if novelty.should_trigger(self.current_step):
                novelties_to_trigger.append(novelty)
        
        # Trigger new novelties
        for novelty in novelties_to_trigger:
            if novelty.trigger(env):
                self.active_novelties.append(novelty)
                self.planned_novelties.remove(novelty)
                step_info['novelties_triggered'].append({
                    'type': novelty.novelty_type.value,
                    'description': novelty.description,
                    'step': self.current_step
                })
                
                # Log novelty
                self.novelty_log.append({
                    'action': 'trigger',
                    'novelty': novelty,
                    'step': self.current_step
                })
        
        # Check for novelties to revert
        novelties_to_revert = []
        for novelty in self.active_novelties:
            novelty.step()
            if novelty.should_revert(self.current_step):
                novelties_to_revert.append(novelty)
        
        # Revert expired novelties
        for novelty in novelties_to_revert:
            if novelty.revert(env):
                self.active_novelties.remove(novelty)
                self.completed_novelties.append(novelty)
                step_info['novelties_reverted'].append({
                    'type': novelty.novelty_type.value,
                    'description': novelty.description,
                    'step': self.current_step
                })
                
                # Log reversion
                self.novelty_log.append({
                    'action': 'revert',
                    'novelty': novelty,
                    'step': self.current_step
                })
        
        return step_info
    
    def get_current_novelties(self) -> List[Dict[str, Any]]:
        """Get information about currently active novelties"""
        return [
            {
                'type': novelty.novelty_type.value,
                'description': novelty.description,
                'steps_active': novelty.steps_active,
                'duration': novelty.duration
            }
            for novelty in self.active_novelties
        ]
    
    def get_novelty_statistics(self) -> Dict[str, Any]:
        """Get comprehensive novelty statistics"""
        total_novelties = len(self.completed_novelties) + len(self.active_novelties) + len(self.planned_novelties)
        
        # Count by type
        type_counts = {}
        all_novelties = self.completed_novelties + self.active_novelties + self.planned_novelties
        for novelty in all_novelties:
            novelty_type = novelty.novelty_type.value
            type_counts[novelty_type] = type_counts.get(novelty_type, 0) + 1
        
        return {
            'total_novelties': total_novelties,
            'completed_novelties': len(self.completed_novelties),
            'active_novelties': len(self.active_novelties),
            'planned_novelties': len(self.planned_novelties),
            'novelties_by_type': type_counts,
            'current_step': self.current_step,
            'novelty_events': len(self.novelty_log)
        }
    
    def reset(self):
        """Reset novelty injector state"""
        # Move active novelties back to planned if they have revert functions
        for novelty in self.active_novelties:
            if novelty.revert_func is not None:
                novelty.active = False
                novelty.triggered = False
                novelty.steps_active = 0
                self.planned_novelties.append(novelty)
        
        # Clear state
        self.active_novelties.clear()
        self.completed_novelties.clear()
        self.current_step = 0
        self.novelty_log.clear()
        
        # Re-sort planned novelties
        self.planned_novelties.sort(key=lambda x: x.trigger_step)
    
    # Novelty Template Creation Functions
    
    def _create_key_color_change_template(self, trigger_step: int, **kwargs) -> NoveltyEvent:
        """Delta novelty: Change key color"""
        old_color = kwargs.get('old_color', 'blue')
        new_color = kwargs.get('new_color', 'red')
        
        def modify_env(env):
            # Find key objects and change their color
            if hasattr(env, 'grid'):
                for x in range(env.grid.width):
                    for y in range(env.grid.height):
                        obj = env.grid.get(x, y)
                        if obj and obj.type == 'key' and obj.color == old_color:
                            obj.color = new_color
        
        def revert_env(env):
            # Revert key colors
            if hasattr(env, 'grid'):
                for x in range(env.grid.width):
                    for y in range(env.grid.height):
                        obj = env.grid.get(x, y)
                        if obj and obj.type == 'key' and obj.color == new_color:
                            obj.color = old_color
        
        return NoveltyEvent(
            novelty_type=NoveltyType.DELTA,
            trigger_step=trigger_step,
            description=f"Key color changed from {old_color} to {new_color}",
            modification_func=modify_env,
            revert_func=revert_env
        )
    
    def _create_door_lock_change_template(self, trigger_step: int, **kwargs) -> NoveltyEvent:
        """Delta novelty: Change door lock requirements"""
        door_color = kwargs.get('door_color', 'blue')
        
        def modify_env(env):
            # Toggle door locked state
            if hasattr(env, 'grid'):
                for x in range(env.grid.width):
                    for y in range(env.grid.height):
                        obj = env.grid.get(x, y)
                        if obj and obj.type == 'door' and obj.color == door_color:
                            obj.is_locked = not obj.is_locked
        
        return NoveltyEvent(
            novelty_type=NoveltyType.DELTA,
            trigger_step=trigger_step,
            description=f"Door lock state changed for {door_color} doors",
            modification_func=modify_env,
            revert_func=modify_env  # Toggle back
        )
    
    def _create_lava_traversal_template(self, trigger_step: int, **kwargs) -> NoveltyEvent:
        """Shortcut novelty: Make lava traversable"""
        
        def modify_env(env):
            # Store original lava properties and make traversable
            if hasattr(env, 'grid'):
                env._original_lava_props = {}
                for x in range(env.grid.width):
                    for y in range(env.grid.height):
                        obj = env.grid.get(x, y)
                        if obj and obj.type == 'lava':
                            env._original_lava_props[(x, y)] = obj.can_overlap()
                            # Make lava traversable (implementation depends on environment)
                            if hasattr(obj, '_can_overlap'):
                                obj._can_overlap = True
        
        def revert_env(env):
            # Restore original lava properties
            if hasattr(env, '_original_lava_props'):
                for (x, y), original_prop in env._original_lava_props.items():
                    obj = env.grid.get(x, y)
                    if obj and obj.type == 'lava':
                        if hasattr(obj, '_can_overlap'):
                            obj._can_overlap = original_prop
        
        return NoveltyEvent(
            novelty_type=NoveltyType.SHORTCUT,
            trigger_step=trigger_step,
            description="Lava becomes traversable",
            modification_func=modify_env,
            revert_func=revert_env
        )
    
    def _create_goal_location_change_template(self, trigger_step: int, **kwargs) -> NoveltyEvent:
        """Barrier novelty: Change goal location"""
        new_pos = kwargs.get('new_pos', None)
        
        def modify_env(env):
            # Store original goal and move it
            if hasattr(env, 'grid') and hasattr(env, 'goal_pos'):
                env._original_goal_pos = env.goal_pos
                
                # Remove goal from current position
                if env.goal_pos:
                    env.grid.set(*env.goal_pos, None)
                
                # Place goal at new position
                if new_pos:
                    env.goal_pos = new_pos
                    # Place goal object (implementation depends on environment)
        
        def revert_env(env):
            # Restore original goal position
            if hasattr(env, '_original_goal_pos'):
                if hasattr(env, 'goal_pos') and env.goal_pos:
                    env.grid.set(*env.goal_pos, None)
                env.goal_pos = env._original_goal_pos
                # Restore goal object
        
        return NoveltyEvent(
            novelty_type=NoveltyType.BARRIER,
            trigger_step=trigger_step,
            description=f"Goal moved to {new_pos}",
            modification_func=modify_env,
            revert_func=revert_env
        )
    
    def _create_wall_removal_template(self, trigger_step: int, **kwargs) -> NoveltyEvent:
        """Shortcut novelty: Remove walls to create shortcuts"""
        wall_positions = kwargs.get('wall_positions', [])
        
        def modify_env(env):
            # Store removed walls and remove them
            if hasattr(env, 'grid'):
                env._removed_walls = {}
                for pos in wall_positions:
                    x, y = pos
                    obj = env.grid.get(x, y)
                    if obj and obj.type == 'wall':
                        env._removed_walls[pos] = obj
                        env.grid.set(x, y, None)
        
        def revert_env(env):
            # Restore removed walls
            if hasattr(env, '_removed_walls'):
                for pos, wall_obj in env._removed_walls.items():
                    x, y = pos
                    env.grid.set(x, y, wall_obj)
        
        return NoveltyEvent(
            novelty_type=NoveltyType.SHORTCUT,
            trigger_step=trigger_step,
            description=f"Removed walls at {wall_positions}",
            modification_func=modify_env,
            revert_func=revert_env
        )
    
    def _create_reward_sign_flip_template(self, trigger_step: int, **kwargs) -> NoveltyEvent:
        """Reward novelty: Flip reward signs"""
        
        def modify_env(env):
            # Flip reward function (implementation depends on environment)
            if hasattr(env, '_reward_multiplier'):
                env._original_reward_multiplier = env._reward_multiplier
                env._reward_multiplier = -env._reward_multiplier
            else:
                env._reward_multiplier = -1.0
                env._original_reward_multiplier = 1.0
        
        def revert_env(env):
            # Restore original rewards
            if hasattr(env, '_original_reward_multiplier'):
                env._reward_multiplier = env._original_reward_multiplier
        
        return NoveltyEvent(
            novelty_type=NoveltyType.REWARD,
            trigger_step=trigger_step,
            description="Reward signs flipped",
            modification_func=modify_env,
            revert_func=revert_env
        )