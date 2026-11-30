"""Autonomous Driving Car in Taxi-v4 using Tabular Q-Learning."""

import os
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium.wrappers import RecordVideo

SEED = 42
ENV_ID = "Taxi-v4"
NUM_EPISODES = 3000
EVAL_EPISODES = 200
MAX_STEPS = 200


def select_action(q_table, state, strategy, param, rng, n_actions=6):
    """Select an action using epsilon-greedy (fixed/decaying) or Boltzmann softmax."""
    if strategy in ("decay_eps", "fixed_eps"):
        if rng.random() < param:
            return int(rng.integers(n_actions))
        max_q = np.max(q_table[state])
        best_actions = np.flatnonzero(q_table[state] == max_q)
        return int(rng.choice(best_actions))

    if strategy == "softmax":
        tau = max(param, 1e-3)
        scaled = q_table[state] / tau
        scaled -= np.max(scaled)  # numerical stability
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        return int(rng.choice(n_actions, p=probs))

    raise ValueError(f"Unknown exploration strategy: {strategy}")


def train_q_learning(
    alpha=0.1,
    gamma=0.99,
    strategy="decay_eps",
    num_episodes=NUM_EPISODES,
    seed=SEED,
):
    """Train a tabular Q-learning agent on Taxi-v4 and return Q-table and training history."""
    rng = np.random.default_rng(seed)
    env = gym.make(ENV_ID)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))

    episode_rewards = np.zeros(num_episodes)

    for ep in range(num_episodes):
        state, _ = env.reset(seed=seed + ep)
        total_reward = 0.0

        if strategy == "decay_eps":
            param = max(0.01, 1.0 * (0.998 ** ep))
        elif strategy == "fixed_eps":
            param = 0.1
        elif strategy == "softmax":
            param = max(0.05, 5.0 * (0.998 ** ep))
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        for _ in range(MAX_STEPS):
            action = select_action(q_table, state, strategy, param, rng, n_actions)
            next_state, reward, terminated, truncated, _ = env.step(action)

            best_next = 0.0 if terminated else np.max(q_table[next_state])
            td_target = reward + gamma * best_next
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            state = next_state
            total_reward += reward
            if terminated or truncated:
                break

        episode_rewards[ep] = total_reward

    env.close()
    return q_table, episode_rewards


def evaluate_policy(q_table, num_episodes=EVAL_EPISODES, seed=SEED + 10000):
    """Evaluate a learned Q-table greedily and return mean, std, and success rate."""
    env = gym.make(ENV_ID)
    rewards = np.zeros(num_episodes)
    successes = 0

    for ep in range(num_episodes):
        state, _ = env.reset(seed=seed + ep)
        total_reward = 0.0

        for _ in range(MAX_STEPS):
            action = int(np.argmax(q_table[state]))
            next_state, reward, terminated, truncated, _ = env.step(action)
            state = next_state
            total_reward += reward
            if terminated:
                successes += 1
                break
            if truncated:
                break

        rewards[ep] = total_reward

    env.close()
    return float(np.mean(rewards)), float(np.std(rewards)), successes / num_episodes


def rolling_stats(values, window=100):
    """Compute rolling mean and standard deviation over a sliding window."""
    means = np.convolve(values, np.ones(window) / window, mode="valid")
    stds = np.array([np.std(values[i : i + window]) for i in range(len(values) - window + 1)])
    return means, stds


def record_agent_video(q_table, folder_name, num_episodes=2, seed=SEED + 5000):
    """Record greedy episode videos for a trained Q-table using Gymnasium RecordVideo."""
    video_dir = os.path.join("videos", folder_name)
    os.makedirs(video_dir, exist_ok=True)

    env = gym.make(ENV_ID, render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=video_dir,
        name_prefix=folder_name,
        episode_trigger=lambda ep: True,
    )

    for ep in range(num_episodes):
        state, _ = env.reset(seed=seed + ep)
        for _ in range(MAX_STEPS):
            action = int(np.argmax(q_table[state]))
            state, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

    env.close()


if __name__ == "__main__":
    strategies = ["decay_eps", "fixed_eps", "softmax"]
    strategy_labels = {
        "decay_eps": "Decaying Epsilon-Greedy",
        "fixed_eps": "Fixed Epsilon-Greedy (0.1)",
        "softmax": "Boltzmann Softmax",
    }

    print("\n=== Exploration Strategy Comparison (alpha=0.1, gamma=0.99) ===")
    strategy_results = {}
    plt.figure(figsize=(9, 4.5))

    for strat in strategies:
        q_tab, hist = train_q_learning(alpha=0.1, gamma=0.99, strategy=strat)
        mean_r, std_r, succ = evaluate_policy(q_tab)
        strategy_results[strat] = (q_tab, hist, mean_r, std_r, succ)
        print(f"  {strategy_labels[strat]:<28} | Mean: {mean_r:+6.2f} | Std: {std_r:5.2f} | Success: {succ:6.1%}")

        rm, rs = rolling_stats(hist, window=100)
        x = np.arange(len(rm)) + 100
        plt.plot(x, rm, label=strategy_labels[strat], linewidth=1.6)
        plt.fill_between(x, rm - rs, rm + rs, alpha=0.15)

    plt.xlabel("Training Episode")
    plt.ylabel("Rolling Mean Reward (window=100)")
    plt.title("Taxi-v4: Exploration Strategy Comparison (Mean +/- 1 Std)")
    plt.ylim(-100, 20)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_exploration_comparison.png", dpi=150)
    plt.close()

    alphas = [0.05, 0.1, 0.3, 0.7]
    alpha_means, alpha_stds = [], []
    alpha_qtables = {}

    print("\n=== Learning Rate Comparison (strategy=decay_eps, gamma=0.99) ===")
    for a in alphas:
        q_tab, _ = train_q_learning(alpha=a, gamma=0.99, strategy="decay_eps")
        mean_r, std_r, succ = evaluate_policy(q_tab)
        alpha_means.append(mean_r)
        alpha_stds.append(std_r)
        alpha_qtables[a] = q_tab
        print(f"  alpha={a:<4} | Mean: {mean_r:+6.2f} | Std: {std_r:5.2f} | Success: {succ:6.1%}")

    plt.figure(figsize=(7.5, 4.2))
    x_pos = np.arange(len(alphas))
    plt.bar(x_pos, alpha_means, yerr=alpha_stds, capsize=6, color="#3498db", alpha=0.85)
    plt.xticks(x_pos, [str(a) for a in alphas])
    plt.xlabel("Learning Rate (alpha)")
    plt.ylabel("Evaluation Mean Reward (+/- 1 Std)")
    plt.title("Effect of Learning Rate on Mean Reward and Deviation")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_learning_rate_comparison.png", dpi=150)
    plt.close()

    gammas = [0.5, 0.8, 0.9, 0.99]
    gamma_means, gamma_stds = [], []
    gamma_qtables = {}

    print("\n=== Discount Factor Comparison (strategy=decay_eps, alpha=0.1) ===")
    for g in gammas:
        q_tab, _ = train_q_learning(alpha=0.1, gamma=g, strategy="decay_eps")
        mean_r, std_r, succ = evaluate_policy(q_tab)
        gamma_means.append(mean_r)
        gamma_stds.append(std_r)
        gamma_qtables[g] = q_tab
        print(f"  gamma={g:<4} | Mean: {mean_r:+6.2f} | Std: {std_r:5.2f} | Success: {succ:6.1%}")

    plt.figure(figsize=(7.5, 4.2))
    x_pos = np.arange(len(gammas))
    plt.bar(x_pos, gamma_means, yerr=gamma_stds, capsize=6, color="#2ecc71", alpha=0.85)
    plt.xticks(x_pos, [str(g) for g in gammas])
    plt.xlabel("Discount Factor (gamma)")
    plt.ylabel("Evaluation Mean Reward (+/- 1 Std)")
    plt.title("Effect of Discount Factor on Mean Reward and Deviation")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_discount_factor_comparison.png", dpi=150)
    plt.close()

    strat_means = [strategy_results[s][2] for s in strategies]
    strat_stds = [strategy_results[s][3] for s in strategies]

    plt.figure(figsize=(7.5, 4.2))
    x_pos = np.arange(len(strategies))
    plt.bar(x_pos, strat_means, yerr=strat_stds, capsize=6, color="#e67e22", alpha=0.85)
    plt.xticks(x_pos, [strategy_labels[s] for s in strategies])
    plt.xlabel("Exploration Strategy")
    plt.ylabel("Evaluation Mean Reward (+/- 1 Std)")
    plt.title("Exploration Strategy Evaluation Reward and Deviation")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_strategy_eval_bars.png", dpi=150)
    plt.close()

    print("\nRecording videos to ./videos/ ...")
    record_agent_video(strategy_results["decay_eps"][0], "strategy_decay_eps")
    record_agent_video(strategy_results["fixed_eps"][0], "strategy_fixed_eps")
    record_agent_video(strategy_results["softmax"][0], "strategy_softmax")
    record_agent_video(alpha_qtables[0.05], "alpha_0.05")
    record_agent_video(alpha_qtables[0.7], "alpha_0.7")
    record_agent_video(gamma_qtables[0.5], "gamma_0.5")
    record_agent_video(gamma_qtables[0.99], "gamma_0.99")
    print("Videos saved successfully.")
