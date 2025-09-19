#!/usr/bin/env python3
import gymnasium as gym
import minigrid
import time
import os
import matplotlib.pyplot as plt
import numpy as np

def test_minigrid_visual():
    # Set up environment variables for headless rendering
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    os.environ['MUJOCO_GL'] = 'egl'
    
    env = None
    
    try:
        # Use rgb_array mode to avoid OpenGL display issues
        env = gym.make('MiniGrid-Empty-8x8-v0', render_mode='rgb_array')
        
        # Reset the environment
        obs, info = env.reset()
        
        print("MiniGrid environment created successfully!")
        print("Using rgb_array rendering mode to avoid graphics issues.")
        print("Images will be saved as PNG files. Press Ctrl+C to stop.")
        
        step_count = 0
        
        # Set up matplotlib for non-interactive plotting
        plt.ion()
        fig, ax = plt.subplots(figsize=(8, 8))
        
        while step_count < 50:  # Limit to 50 steps for demo
            # Take a random action
            action = env.action_space.sample()
            
            # Step the environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Render the environment and get RGB array
            rgb_array = env.render()
            
            # Display the image
            ax.clear()
            ax.imshow(rgb_array)
            ax.set_title(f"Step {step_count}")
            ax.axis('off')
            plt.pause(0.2)
            
            # Save image every 10 steps
            if step_count % 10 == 0:
                output_dir = 'minigrid_outputs'
                os.makedirs(output_dir, exist_ok=True)
                filename = f'{output_dir}/minigrid_step_{step_count}.png'
                plt.savefig(filename, bbox_inches='tight', dpi=150)
                print(f"Saved {filename}")
            
            step_count += 1
            
            # Reset if episode is done
            if terminated or truncated:
                print(f"Episode finished after {step_count} steps. Starting new episode...")
                obs, info = env.reset()
                step_count = 0
                time.sleep(1)
        
        print("Demo completed! Check the generated PNG files.")
                
    except Exception as e:
        print(f"Visual rendering failed: {e}")
        print("Trying fallback without matplotlib...")
        
        try:
            # Fallback: just test basic rendering
            if env is None:
                env = gym.make('MiniGrid-Empty-8x8-v0', render_mode='rgb_array')
            
            obs, info = env.reset()
            rgb_array = env.render()
            
            print(f"Basic rendering successful! RGB array shape: {rgb_array.shape}")
            print("MiniGrid is working, but display issues prevent visual output.")
            
        except Exception as fallback_error:
            print(f"Even fallback failed: {fallback_error}")
            print("There may be deeper issues with the graphics setup.")
    
    finally:
        if env is not None:
            try:
                env.close()
            except:
                pass
        plt.close('all')
        print("Environment closed.")

if __name__ == "__main__":
    test_minigrid_visual()