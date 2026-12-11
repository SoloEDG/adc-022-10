"""Compatibility helpers for NumPy 2.x on Python 3.9."""
import numpy as np


def seed_sequence(seed: int, key: int):
    return np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(key) & 0xFFFFFFFF])
