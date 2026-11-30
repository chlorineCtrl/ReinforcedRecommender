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
