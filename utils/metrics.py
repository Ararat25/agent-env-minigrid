import numpy as np


def compute_metrics(trajectories):
    if len(trajectories) == 0:
        return {"success_rate": 0.0, "avg_return": 0.0, "avg_steps": 0.0, "num_episodes": 0}

    successes = [t.get('success', False) for t in trajectories]
    returns = [t.get('total_reward', 0.0) for t in trajectories]
    steps = [t.get('num_steps', 0) for t in trajectories]

    return {
        "success_rate": np.mean(successes),
        "avg_return": np.mean(returns),
        "avg_steps": np.mean(steps),
        "min_steps": min(steps),
        "max_steps": max(steps),
        "num_episodes": len(trajectories),
        "num_successes": sum(successes),
    }


def compute_action_accuracy(predictions, targets):
    correct = sum(1 for p, t in zip(predictions, targets) if p == t)
    return correct / len(predictions) if len(predictions) > 0 else 0.0


def compute_action_distribution(trajectories):
    all_actions = []
    for t in trajectories:
        for step in t.get('trajectory', []):
            all_actions.append(step.get('action', 'unknown'))
    unique, counts = np.unique(all_actions, return_counts=True)
    return dict(zip(unique, counts.tolist()))


def compute_sample_efficiency(returns_by_step, target_return=0.9):
    for step, ret in enumerate(returns_by_step):
        if ret >= target_return:
            return step
    return len(returns_by_step)


def make_summary_table(sft_metrics, grpo_action_metrics, grpo_text_action_metrics):
    header = f"{'Method':<25} {'Sample Efficiency':>18} {'Success Rate':>14} {'Avg Return':>12}"
    sep = "-" * len(header)
    rows = [
        header,
        sep,
        f"{'SFT':<25} {sft_metrics.get('sample_efficiency', 'N/A'):>18} {sft_metrics.get('success_rate', 0):>13.1%} {sft_metrics.get('avg_return', 0):>11.2f}",
        f"{'GRPO-action':<25} {grpo_action_metrics.get('sample_efficiency', 'N/A'):>18} {grpo_action_metrics.get('success_rate', 0):>13.1%} {grpo_action_metrics.get('avg_return', 0):>11.2f}",
        f"{'GRPO-text+action':<25} {grpo_text_action_metrics.get('sample_efficiency', 'N/A'):>18} {grpo_text_action_metrics.get('success_rate', 0):>13.1%} {grpo_text_action_metrics.get('avg_return', 0):>11.2f}",
        sep,
    ]
    return "\n".join(rows)
