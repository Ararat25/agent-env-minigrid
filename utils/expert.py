import numpy as np
from collections import deque

from utils.env import MiniGridEnvWrapper


DIRECTION_VECTORS = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def bfs_shortest_path(grid_encoding, start, goal):
    width, height = grid_encoding.shape
    visited = set()
    parent = {}
    q = deque()
    q.append(start)
    visited.add(start)

    while q:
        current = q.popleft()
        if current == goal:
            path = []
            while current != start:
                path.append(current)
                current = parent[current]
            path.append(start)
            return list(reversed(path))

        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = current[0] + dx, current[1] + dy
            neighbor = (nx, ny)
            if 0 <= nx < width and 0 <= ny < height and neighbor not in visited:
                cell = grid_encoding[nx, ny]
                if cell != 1:
                    visited.add(neighbor)
                    parent[neighbor] = current
                    q.append(neighbor)
    return None


def get_action_to_goal(agent_pos, agent_dir, goal_pos, grid_encoding):
    path = bfs_shortest_path(grid_encoding, (int(agent_pos[0]), int(agent_pos[1])), (int(goal_pos[0]), int(goal_pos[1])))
    if path is None or len(path) < 2:
        return "forward"

    next_pos = path[1]
    dx = next_pos[0] - agent_pos[0]
    dy = next_pos[1] - agent_pos[1]

    target_dir = None
    for d, (vx, vy) in enumerate(DIRECTION_VECTORS):
        if (vx, vy) == (dx, dy):
            target_dir = d
            break
    if target_dir is None:
        return "forward"

    if agent_dir == target_dir:
        return "forward"
    elif (agent_dir + 1) % 4 == target_dir:
        return "right"
    elif (agent_dir - 1) % 4 == target_dir:
        return "left"
    else:
        return "left"


def roll_out_episode(env, seed=None, max_steps=100):
    obs, info = env.reset(seed=seed)
    trajectory = []
    total_reward = 0
    goal_pos = env.get_goal_pos()

    for step in range(max_steps):
        agent_pos = env.get_agent_pos()
        agent_dir = env.get_agent_dir()
        grid_encoding = env.get_grid_encoding()
        action = get_action_to_goal(agent_pos, agent_dir, goal_pos, grid_encoding)
        next_obs, reward, terminated, truncated, info = env.step(action)
        trajectory.append({
            'obs': obs,
            'action': action,
            'action_id': MiniGridEnvWrapper.action_name_to_id(action),
            'reward': reward,
            'done': terminated or truncated,
            'agent_pos': agent_pos,
            'agent_dir': agent_dir,
        })
        total_reward += reward
        obs = next_obs
        if terminated or truncated:
            break

    return trajectory, total_reward


class BFSExpert:
    def __init__(self, env_name="MiniGrid-Empty-6x6-v0"):
        self.env_name = env_name

    def collect_episodes(self, num_episodes=5000, seed_offset=0):
        all_trajectories = []
        env = MiniGridEnvWrapper(self.env_name)

        for ep in range(num_episodes):
            seed = seed_offset + ep
            trajectory, total_reward = roll_out_episode(env, seed=seed)
            all_trajectories.append({
                'episode_id': ep,
                'seed': seed,
                'trajectory': trajectory,
                'total_reward': total_reward,
                'success': total_reward >= 0.9,
                'num_steps': len(trajectory),
            })

        env.close()
        return all_trajectories
