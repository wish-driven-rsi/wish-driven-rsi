from multiprocessing import Pool

import math

def calculate_factorial(number: int) -> tuple:
    return (number, math.factorial(number))

def task_func(numbers):
    # TODO: implement this function.
    pass
