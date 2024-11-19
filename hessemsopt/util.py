
import random

import numpy as np

# ##
# ## Sampling functions for the population functions
# ##

def uniform(bounds):
    """Sample uniformely between bounds[0] and bounds[1]"""
    return np.random.uniform(*bounds)


def weighted_random_value(
    ranges=((0.95, 1), (0.8, 0.95), (0.5, 0.8)),
    weights=(0.8, 0.1, 0.1)
    ):
    """Sample with a weighted probability in a specified range. The weight
    determines the probability with which a corresponding range is chosen. In
    this range, the value is sampled uniformely."""
    selected_range = random.choices(ranges, weights=weights, k=1)[0]
    return uniform(selected_range)
