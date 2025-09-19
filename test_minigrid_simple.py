#!/usr/bin/env python3
import gymnasium as gym
import minigrid
import time

def test_minigrid():
    # Create a MiniGrid environment with rgb_array rendering
    env = gym.make('MiniGrid-Empty-8x8-v0', render_mode='rgb_array')
    
    # Reset the environment
    obs, info = env.reset()
    
    print("MiniGrid environment created successfully!")
    print("Running agent simulation...")
    
    # Run for a limited number of steps
    max_steps = 50
    
    for step in range(max_steps):
        # Take a random action
        action = env.action_space.sample()
        
        # Step the environment
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Get the rendered frame
        frame = env.render()
        
        # Print step info
        print(f"Step {step + 1}: Action={action}, Reward={reward}")
        
        # Reset if episode is done
        if terminated or truncated:
            print(f"Episode finished! Goal reached or truncated.")
            obs, info = env.reset()
    
    env.close()
    print("Test completed successfully!")

if __name__ == "__main__":
    test_minigrid()