import gymnasium as gym
import minigrid
import numpy as np
from PIL import Image

minigrid.register_minigrid_envs()


ACTION_MEANING = {
    0: "left",
    1: "right",
    2: "forward",
    3: "pickup",
    4: "drop",
    5: "toggle",
    6: "done"
}

ACTION_TO_ID = {v: k for k, v in ACTION_MEANING.items()}

VALID_ACTIONS_FOR_EMPTY = ["left", "right", "forward", "done"]


class MiniGridEnvWrapper:
    def __init__(self, env_name="MiniGrid-Empty-6x6-v0", seed=None, max_steps=None):
        self.env_name = env_name
        self.env = gym.make(env_name)
        if seed is not None:
            self.env.reset(seed=seed)
        self.current_obs = None

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        self.current_obs = obs
        return obs, info

    def step(self, action):
        if isinstance(action, str):
            action = ACTION_TO_ID[action]
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_obs = obs
        return obs, reward, terminated, truncated, info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    def get_goal_pos(self):
        grid = self.env.unwrapped.grid
        for i in range(grid.width):
            for j in range(grid.height):
                cell = grid.get(i, j)
                if cell is not None and cell.type == "goal":
                    return (i, j)
        return None

    def get_agent_pos(self):
        return self.env.unwrapped.agent_pos

    def get_agent_dir(self):
        return self.env.unwrapped.agent_dir

    def get_grid_encoding(self):
        grid = self.env.unwrapped.grid
        width, height = grid.width, grid.height
        encoding = np.zeros((width, height), dtype=int)
        for i in range(width):
            for j in range(height):
                cell = grid.get(i, j)
                if cell is None:
                    encoding[i, j] = 0
                elif cell.type == "wall":
                    encoding[i, j] = 1
                elif cell.type == "goal":
                    encoding[i, j] = 2
                elif cell.type == "agent":
                    encoding[i, j] = 3
        return encoding

    def get_image_tensor(self):
        if self.current_obs is None:
            return None
        img = self.current_obs['image']
        img_pil = Image.fromarray(img).convert('RGB')
        return img_pil

    @staticmethod
    def action_id_to_name(action_id):
        return ACTION_MEANING.get(action_id, "unknown")

    @staticmethod
    def action_name_to_id(action_name):
        return ACTION_TO_ID.get(action_name, -1)
