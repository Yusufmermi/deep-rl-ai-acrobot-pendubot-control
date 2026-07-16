import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import os
import time

# --- 1. CUSTOM REWARD WRAPPER FOR POTENTIAL ENERGY ---
class PotentialEnergyRewardWrapper(gym.Wrapper):
    """
    Custom reward wrapper for the Acrobot environment.
    Replaces the standard sparse reward with an exponential potential energy reward
    to encourage swing-up and strict stabilization at the top equilibrium.
    """
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Override termination to ensure continuous balancing testing
        terminated = False 
        
        state = self.env.unwrapped.state # [theta1, theta2, dtheta1, dtheta2]
        theta1, theta2, dtheta1, dtheta2 = state
        
        # Calculate the vertical (Y) position of the end effector. (-2 is lowest, +2 is highest)
        tip_y = -np.cos(theta1) - np.cos(theta1 + theta2)
        
        # --- EXPONENTIAL HEIGHT REWARD ---
        # Exponential scaling encourages the agent to prioritize the topmost position
        new_reward = np.exp(tip_y) 
        
        # --- TOP STABILIZATION REWARD ---
        if tip_y > 1.8:
            # Grant a stabilization bonus and penalize joint velocities to minimize vibrations
            new_reward += 15.0 
            new_reward -= 0.1 * (dtheta1**2 + dtheta2**2)
        
        return obs, new_reward, terminated, truncated, info

# --- 2. MAIN EXECUTION ---
def main():
    model_name = "acrobot_ppo_model"
    log_dir = "./logs/"
    os.makedirs(log_dir, exist_ok=True)

    # ENVIRONMENT SETUP
    base_env = gym.make("Acrobot-v1")
    env = PotentialEnergyRewardWrapper(base_env)
    env = Monitor(env, log_dir)

    # MODEL LOADING OR INITIALIZATION
    if os.path.exists(f"{model_name}.zip"):
        print(f"\n[+] Loading pre-trained model: '{model_name}.zip'")
        model = PPO.load(model_name, env=env)
    else:
        print("\n[-] Pre-trained model not found. Initializing new PPO policy...")
        # ent_coef=0.05 introduces entropy for better exploration during early training
        model = PPO("MlpPolicy", env, verbose=1, ent_coef=0.05, learning_rate=0.0003)

    # TRAINING PHASE
    print("Training initiated...")
    model.learn(total_timesteps=300000)
    model.save(model_name)
    print("Training completed and model saved.")

    # --- VISUALIZATION AND EVALUATION ---
    render_env = gym.make("Acrobot-v1", render_mode="human")
    test_env = PotentialEnergyRewardWrapper(render_env)
    obs, info = test_env.reset()
    
    print("\n--- VISUAL EVALUATION STARTED ---")
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = test_env.step(action)
        time.sleep(1.0/60.0) # Limit to 60 FPS for human viewing
        if terminated or truncated:
            obs, info = test_env.reset()

if __name__ == "__main__":
    main()