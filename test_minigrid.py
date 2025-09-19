#!/usr/bin/env python3
import gymnasium as gym
import minigrid
import time
import random

def test_minigrid():
    # Create a MiniGrid environment
    env = gym.make('MiniGrid-Empty-8x8-v0', render_mode='human')
    
    # Reset the environment
    obs, info = env.reset()
    
    print("MiniGrid environment created successfully!")
    print("Agent will move randomly around the grid...")
    print("Close the window to stop the simulation.")
    
    # Run for a limited number of steps
    max_steps = 500
    step_count = 0
    
    try:
        while step_count < max_steps:
            # Take a random action
            action = env.action_space.sample()
            
            # Step the environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Render the environment
            env.render()
            
            # Add a small delay to make the movement visible
            time.sleep(0.1)
            
            step_count += 1
            
            # Reset if episode is done
            if terminated or truncated:
                print(f"Episode finished after {step_count} steps. Resetting...")
                obs, info = env.reset()
                step_count = 0
                time.sleep(1)  # Pause before starting new episode
                
    except KeyboardInterrupt:
        print("\nStopping simulation...")
    
    finally:
        env.close()
        print("Environment closed.")

if __name__ == "__main__":
    test_minigrid()