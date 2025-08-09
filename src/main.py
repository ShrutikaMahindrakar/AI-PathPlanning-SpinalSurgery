# from src.environment.spinal_env import SpinalPathPlanningEnv

# def main():
#     # Initialize the custom spinal path planning environment
#     env = SpinalPathPlanningEnv()

#     # Reset the environment to get the initial observation
#     obs = env.reset()

#     done = False

#     while not done:
#         # Sample a random action (this will later be replaced by an RL agent)
#         action = env.action_space.sample()

#         # Apply the action and receive the next state, reward, and done flag
#         obs, reward, done, info = env.step(action)

#         # Render the current state of the environment
#         env.render()

#         # Print the reward for each step
#         print(f"Reward: {reward}")

#     # Close the environment properly
#     env.close()

# if __name__ == "__main__":
#     main()
   


#################

from src.agents.rl_agent import RLAgent

def main():
    agent = RLAgent()

    # Train the model
    agent.train()

    # Test the model
    agent.test(episodes=50)

if __name__ == "__main__":
    main()
