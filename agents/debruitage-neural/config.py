"""Configuration commune du chantier debruitage-neural."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(BASE_DIR, "runs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Modele
CHANNELS = 28
HIDDEN = 4
KERNEL = 7

# Entrainement (CPU, 2 threads pour rester discret sur une machine partagee)
STEPS_PER_STAGE = 250
SINGLE_STEPS = 3 * STEPS_PER_STAGE
BATCH_SIZE = 32
LR = 1e-3
TORCH_THREADS = 2

# Seuil de sortie anticipee : milieu geometrique des ecarts-types de bruit nominaux
# 0 dB (1.0), 5 dB (0.5623), 10 dB (0.3162)
import math
TAU_EXIT = math.sqrt(10 ** (-5 / 20.0) * 10 ** (-10 / 20.0))  # ~0.4217

TEST_SEEDS = (0, 1, 2)
