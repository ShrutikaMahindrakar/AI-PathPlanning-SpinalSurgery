import gym
from gym import spaces
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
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

    def __init__(self, space_size=10.0, max_steps=200, seed=None, randomize_obstacles=False):
        super().__init__()

        self.space_size = space_size
        self.max_steps = max_steps
        self.current_step = 0
        self.seed(seed)
        self.tool_radius=0.3
        self.randomize_obstacles = randomize_obstacles

         # RNG
        self.np_random, _ = gym.utils.seeding.np_random(seed)

        # Observation space: [tool_x, tool_y, target_x, target_y]
        low_obs = np.array([0, 0, 0, 0], dtype=np.float32)
        high_obs = np.array([self.space_size, self.space_size, self.space_size, self.space_size], dtype=np.float32)
        self.observation_space = spaces.Box(low=low_obs, high=high_obs, dtype=np.float32)

        # Action space: delta_x, delta_y bounded by max_step_size
        self.max_step_size = 1.0
        self.action_space = spaces.Box(low=np.array([-self.max_step_size, -self.max_step_size],dtype=np.float32),
                                       high=np.array([self.max_step_size, self.max_step_size],dtype=np.float32),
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
        self.prev_positions = [] 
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

          # Distance before move (for shaping)
        prev_dist = np.linalg.norm(self.tool_pos - self.target_pos)

        # Collision check
        if self._check_collision(next_pos):
            reward = -50.0
            done = True
        else:
            self.tool_pos = next_pos
            dist_to_target = np.linalg.norm(self.tool_pos - self.target_pos)
            # reward = -dist_to_target  # negative distance encourages closeness

            # Reward shaping: small bonus for moving closer
            shaping_reward = (prev_dist - dist_to_target) * 10.0
            reward = shaping_reward + 0.1

            # Target reached
            # done = dist_to_target < 0.5

            if dist_to_target < 0.5:
                reward += 200.0
                done = True

            elif dist_to_target  > self.space_size * 0.75:  # too far from goal
                reward -= 5.0
                done = True

            elif self.current_step >= self.max_steps:
                done = True

            else:
                done = False
                    # Optional step penalty to encourage faster completion
                reward -= 0.05


        obs = self._get_obs()
        info = {"step": self.current_step, 
                "distance": np.linalg.norm(self.tool_pos - self.target_pos),
                 "done_reason": (
            "collision" if done and reward == -50.0 else
            "goal_reached" if done and reward > 0 else
            "too_far" if done and reward < 0 else
            "max_steps" if done and self.current_step >= self.max_steps else
            "ongoing")
                }

            # Track positions to detect stuck
        self.prev_positions.append(self.tool_pos.copy())
        if len(self.prev_positions) > 10:
            self.prev_positions.pop(0)

        if len(self.prev_positions) == 10:
            movement = np.linalg.norm(self.prev_positions[-1] - self.prev_positions[0])
            if movement < 1e-3:  # no meaningful movement over 10 steps
                reward -= 5.0  # penalty for stuck
                done = True
                info["done_reason"] = "stuck"

        return obs, reward, done, info

    def _check_collision(self, pos):
        """Returns True if pos collides with any obstacle."""
        for obs in self.obstacles:
            if np.linalg.norm(pos - np.array([obs.x, obs.y])) <  (obs.radius + self.tool_radius):
                return True
        return False

    def _get_obs(self):
        return np.concatenate([self.tool_pos, self.target_pos]).astype(np.float32) / self.space_size

    def render(self, mode='human'):
        if mode == 'human':
            self._render_human()
        elif mode == 'rgb_array':
            return self._render_rgb_array()
        else:
            raise NotImplementedError(f"Render mode {mode} not supported.")

    # def _render_human(self):
    #     plt.figure(figsize=(6,6))
    #     plt.xlim(0, self.space_size)
    #     plt.ylim(0, self.space_size)

    #     # Draw obstacles
    #     for obs in self.obstacles:
    #         circle = plt.Circle((obs.x, obs.y), obs.radius, color='red', alpha=0.5)
    #         plt.gca().add_patch(circle)

    #     # Draw tool
    #     plt.plot(self.tool_pos[0], self.tool_pos[1], 'bo', label='Tool')

    #     # Draw target
    #     plt.plot(self.target_pos[0], self.target_pos[1], 'gx', label='Target')

    #     plt.legend()
    #     plt.title(f'Step: {self.current_step}')
    #     plt.grid(True)
    #     plt.show()

    # def _render_rgb_array(self):
    #     # Optional: implement offscreen rendering if needed
    #     pass

    # def close(self):
    #     plt.close('all')
    # #########################################

    # def _render_human(self):
    #     if not hasattr(self, 'fig'):
    #         self.fig, self.ax = plt.subplots(figsize=(6, 6))
    #         self.ax.set_xlim(0, self.space_size)
    #         self.ax.set_ylim(0, self.space_size)
    #         self.tool_plot, = self.ax.plot([], [], 'bo', label='Tool')
    #         self.target_plot, = self.ax.plot([], [], 'gx', label='Target')
    #         self.obstacle_patches = []

    #     for obs in self.obstacles:
    #         circle = plt.Circle((obs.x, obs.y), obs.radius, color='red', alpha=0.5)
    #         self.ax.add_patch(circle)
    #         self.obstacle_patches.append(circle)

    #         self.ax.legend()
    #         self.ax.set_title('Spinal Path Planning Environment')
    #         self.ax.grid(True)

    # # Update positions
    #     self.tool_plot.set_data(self.tool_pos[0], self.tool_pos[1])
    #     self.target_plot.set_data(self.target_pos[0], self.target_pos[1])
    #     self.ax.set_title(f'Step: {self.current_step}')

    #     plt.pause(0.1)  # Pause for animation effect

    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    def _render_human(self):
    # Create figure once
        if not hasattr(self, 'fig'):
            self.fig, self.ax = plt.subplots(figsize=(6, 6))
            self.ax.set_xlim(0, self.space_size)
            self.ax.set_ylim(0, self.space_size)

            # Obstacles (static)
            for obs in self.obstacles:
                circle = self.patches.Circle((obs.x, obs.y), obs.radius, color='red', alpha=0.5)
                self.ax.add_patch(circle)

            # Tool (movable)
            self.tool_circle = self.patches.Circle(
                (self.tool_pos[0], self.tool_pos[1]),
                self.tool_radius,
                color='blue', fill=True
            )
            self.ax.add_patch(self.tool_circle)

            # Target (static)
            self.target_marker, = self.ax.plot(
                self.target_pos[0], self.target_pos[1],
                'gx', markersize=10, label="Target"
            )

            self.ax.legend()
            self.ax.set_title('Spinal Path Planning Environment')
            self.ax.grid(True)

            plt.ion()
            plt.show()

        # Update tool position
        self.tool_circle.center = (float(self.tool_pos[0]), float(self.tool_pos[1]))

        # Update target position
        self.target_marker.set_data([self.target_pos[0]], [self.target_pos[1]])

        # Update title
        self.ax.set_title(f"Step: {self.current_step}")

        self.fig.canvas.draw()
        plt.pause(0.01)

        # Add close method
    def close(self):
        plt.close('all')




