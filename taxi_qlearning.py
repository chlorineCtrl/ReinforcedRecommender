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
