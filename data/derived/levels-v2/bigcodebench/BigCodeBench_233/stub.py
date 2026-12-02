import random

import matplotlib.pyplot as plt

class Object:
    value = 0

    def __init__(self, value=None):
        if value is None:
            self.value = random.gauss(0, 1)
        else:
            self.value = value

def task_func(obj_list, attr, num_bins=30, seed=0):
    # TODO: implement this function.
    pass
