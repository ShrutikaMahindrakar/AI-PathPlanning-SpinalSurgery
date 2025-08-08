import gym
from gym import spaces
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

@dataclass
class Obstacle:
    x: float
    y: float
    radius: float

class SpinalPathPlanningEnv(gym.Env):
    """
    AI-based path planning environment for flexible surgical tool navigation in spinal surgery.
    
    Tool navigates a 2D continuous space avoiding circular obstacles to reach a target.
    """

    metadata = {'render.modes': ['human', 'rgb_array']}

    def __init__(self, space_size=10.0, max_steps=100, seed=None):
        super().__init__()

        self.space_size = space_size
        self.max_steps = max_steps
        self.current_step = 0
        self.seed(seed)

        # Observation space: [tool_x, tool_y, target_x, target_y]
        low_obs = np.array([0, 0, 0, 0], dtype=np.float32)
        high_obs = np.array([space_size, space_size, space_size, space_size], dtype=np.float32)
        self.observation_space = spaces.Box(low=low_obs, high=high_obs, dtype=np.float32)

        # Action space: delta_x, delta_y bounded by max_step_size
        self.max_step_size = 1.0
        self.action_space = spaces.Box(low=np.array([-self.max_step_size, -self.max_step_size]),
                                       high=np.array([self.max_step_size, self.max_step_size]),
                                       dtype=np.float32)

        # Obstacles - List of Obstacle instances for clarity
        self.obstacles = [
            Obstacle(3.0, 5.0, 1.0),
            Obstacle(6.0, 7.0, 1.5),
            Obstacle(5.0, 3.0, 1.0),
        ]

        self.reset()

    def seed(self, seed=None):
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def reset(self):
        self.current_step = 0
        self.tool_pos = np.array([0.0, 0.0], dtype=np.float32)

        # Target position randomized but sufficiently far from start
        self.target_pos = self._sample_target_position(min_distance=5.0)

        return self._get_obs()

    def _sample_target_position(self, min_distance=5.0):
        """Sample a valid target position far enough from start."""
        while True:
            pos = self.np_random.uniform(low=0, high=self.space_size, size=(2,))
            if np.linalg.norm(pos - self.tool_pos) >= min_distance:
                return pos.astype(np.float32)

    def step(self, action):
        self.current_step += 1

        action = np.clip(action, self.action_space.low, self.action_space.high)
        next_pos = self.tool_pos + action
        next_pos = np.clip(next_pos, 0, self.space_size)

        # Collision check
        if self._check_collision(next_pos):
            reward = -100.0
            done = True
        else:
            self.tool_pos = next_pos
            dist_to_target = np.linalg.norm(self.tool_pos - self.target_pos)
            reward = -dist_to_target  # negative distance encourages closeness

            # Target reached
            done = dist_to_target < 0.5

            if done:
                reward = 100.0
            elif self.current_step >= self.max_steps:
                done = True

        obs = self._get_obs()
        info = {"step": self.current_step}

        return obs, reward, done, info

    def _check_collision(self, pos):
        """Returns True if pos collides with any obstacle."""
        for obs in self.obstacles:
            if np.linalg.norm(pos - np.array([obs.x, obs.y])) < obs.radius:
                return True
        return False

    def _get_obs(self):
        return np.concatenate([self.tool_pos, self.target_pos]).astype(np.float32)

    def render(self, mode='human'):
        if mode == 'human':
            self._render_human()
        elif mode == 'rgb_array':
            return self._render_rgb_array()
        else:
            raise NotImplementedError(f"Render mode {mode} not supported.")

    def _render_human(self):
        plt.figure(figsize=(6,6))
        plt.xlim(0, self.space_size)
        plt.ylim(0, self.space_size)

        # Draw obstacles
        for obs in self.obstacles:
            circle = plt.Circle((obs.x, obs.y), obs.radius, color='red', alpha=0.5)
            plt.gca().add_patch(circle)

        # Draw tool
        plt.plot(self.tool_pos[0], self.tool_pos[1], 'bo', label='Tool')

        # Draw target
        plt.plot(self.target_pos[0], self.target_pos[1], 'gx', label='Target')

        plt.legend()
        plt.title(f'Step: {self.current_step}')
        plt.grid(True)
        plt.show()

    def _render_rgb_array(self):
        # Optional: implement offscreen rendering if needed
        pass

    def close(self):
        plt.close('all')


# for testing the above code 

if __name__ == "__main__":
    env = SpinalPathPlanningEnv()
    obs = env.reset()
    done = False

    while not done:
        action = env.action_space.sample()  # random action
        obs, reward, done, info = env.step(action)
        env.render()
        print(f"Reward: {reward}")

    env.close()
