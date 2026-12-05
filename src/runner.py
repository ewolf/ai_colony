"""
"""
import minigrid_colony
import gymnasium as gym
import minigrid  # noqa: F401  -- registers the MiniGrid-* environments with gymnasium

class runner:
    def __init__(self, level="MiniGrid-Empty-5x5-v0", render_mode=None):
        self.render_mode = render_mode  # "human" to watch, None for headless
        self.colony = minigrid_colony.minigrid_colony()
        self.minigrid = gym.make(level, render_mode=self.render_mode)

    def run_level(self, level=None, seed=None):
        if level is not None:
            self.minigrid.close()
            self.minigrid = gym.make(level, render_mode=self.render_mode)
        state, info = self.minigrid.reset(seed=seed)
        total_reward = 0.0
        while True:
            action = self.colony.act(state)
            state, reward, terminated, truncated, info = self.minigrid.step(action)
            total_reward += reward
            if terminated or truncated:
                return total_reward
