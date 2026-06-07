import os
import sys
import argparse
import pickle
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.expert import BFSExpert
from utils.metrics import compute_metrics


def main():
    parser = argparse.ArgumentParser(description="Collect expert trajectories using BFS")
    parser.add_argument("--num_episodes", type=int, default=5000, help="Number of episodes to collect")
    parser.add_argument("--seed_offset", type=int, default=42, help="Random seed offset")
    parser.add_argument("--env_name", type=str, default="MiniGrid-Empty-6x6-v0", help="MiniGrid environment name")
    parser.add_argument("--output_dir", type=str, default="data", help="Output directory")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split ratio")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Collecting {args.num_episodes} episodes using BFS expert...")

    expert = BFSExpert(env_name=args.env_name)
    all_trajectories = expert.collect_episodes(
        num_episodes=args.num_episodes,
        seed_offset=args.seed_offset
    )

    np.random.seed(args.seed_offset)
    np.random.shuffle(all_trajectories)

    split_idx = int(len(all_trajectories) * (1 - args.val_split))
    train_data = all_trajectories[:split_idx]
    val_data = all_trajectories[split_idx:]

    train_path = os.path.join(args.output_dir, "train_trajectories.pkl")
    val_path = os.path.join(args.output_dir, "val_trajectories.pkl")

    with open(train_path, "wb") as f:
        pickle.dump(train_data, f)
    with open(val_path, "wb") as f:
        pickle.dump(val_data, f)

    train_metrics = compute_metrics(train_data)
    val_metrics = compute_metrics(val_data)

    print(f"\nTrain: {len(train_data)} episodes -> Success rate: {train_metrics['success_rate']:.1%}, Avg steps: {train_metrics['avg_steps']:.1f}")
    print(f"Val:   {len(val_data)} episodes -> Success rate: {val_metrics['success_rate']:.1%}, Avg steps: {val_metrics['avg_steps']:.1f}")
    print(f"Saved to {train_path} and {val_path}")


if __name__ == "__main__":
    main()
