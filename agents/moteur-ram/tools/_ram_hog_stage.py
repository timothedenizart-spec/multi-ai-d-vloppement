"""Etape de test qui alloue jusqu'a ce que la garde du moteur la tue."""
import time

import numpy as np


def compute(ctx):
    chunks = []
    while True:
        arr = np.empty(64 * 1024 * 1024, dtype=np.uint8)
        arr[::4096] = 1
        chunks.append(arr)
        time.sleep(0.002)
    return {"metrics": {}}
