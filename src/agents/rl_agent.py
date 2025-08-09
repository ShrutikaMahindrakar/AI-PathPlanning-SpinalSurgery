import os
import logging
import random
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, StopTrainingOnRewardThreshold
from src.environment.spinal_env import SpinalPathPlanningEnv

class RLAgent:
    def __init__(self, model_dir="models/ppo_spinal", log_dir="logs/", timesteps=100_000, eval_freq=10_000,seed=42):
        self.model_dir = model_dir
        self.log_dir = log_dir
        self.timesteps = timesteps
        self.eval_freq = eval_freq
        self.seed = seed

        # Set seeds for reproducibility
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        # Setup directories
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        # Setup logger
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger("RLAgent")

        # Initialize vectorized environment with monitoring (for logging stats)
        def make_env():
            env = SpinalPathPlanningEnv()
            env.seed(self.seed)  # Set seed for your environment here
            return env

        env = DummyVecEnv([make_env])
        self.env = VecMonitor(env, filename=os.path.join(self.log_dir, "monitor.csv"))

        # Create PPO model with MLP policy and customized hyperparameters
        self.model = PPO(
            "MlpPolicy",
            self.env,
            verbose=1,
            tensorboard_log=self.log_dir,
            learning_rate=1e-4,
            batch_size=32,
            n_steps=4096,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.05,
            max_grad_norm=0.5,
            seed=self.seed,
        )

    def train(self):
        self.logger.info(f"Starting training for {self.timesteps} timesteps...")
        
        # Callbacks for checkpointing, evaluation, early stopping
        checkpoint_callback = CheckpointCallback(save_freq=5_000, save_path=self.model_dir, name_prefix="ppo_spinal")
        
        # Evaluate agent every eval_freq steps on a single environment, stopping if reward threshold reached
        stop_callback = StopTrainingOnRewardThreshold(reward_threshold=200, verbose=1)
        eval_callback = EvalCallback(
            self.env,
            best_model_save_path=self.model_dir,
            log_path=self.log_dir,
            eval_freq=self.eval_freq,
            deterministic=True,
            render=False,
            callback_after_eval=stop_callback,
        )
        
        self.model.learn(total_timesteps=self.timesteps, callback=[checkpoint_callback, eval_callback])
        self.model.save(os.path.join(self.model_dir, "final_model"))
        self.logger.info(f"Training complete. Model saved to {self.model_dir}")

    def test(self, episodes=5, render=True):
        # Load the latest model if available
        model_path = os.path.join(self.model_dir, "final_model.zip")
        if os.path.exists(model_path):
            self.model = PPO.load(model_path)
            self.logger.info(f"Loaded model from {model_path}")
        else:
            self.logger.warning("Model not found. Testing untrained model.")

        env = SpinalPathPlanningEnv()
        for ep in range(episodes):
            obs = env.reset()
            done = False
            total_reward = 0
            step_count = 0
            done_reason = None
            while not done:
                action, _states = self.model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                total_reward += reward
                step_count +=1
                done_reason = info.get("done_reason", None)

                if render:
                    env.render()

                 # Safety break: prevent infinite loop if done never triggers
                if step_count >= env.max_steps:
                    self.logger.warning(f"Episode {ep + 1} reached max steps {env.max_steps} without done=True.")
                    break

            self.logger.info(f"Episode {ep + 1}: Total Reward = {total_reward}, Steps = {step_count}, Done Reason = {done_reason}")
        env.close()
