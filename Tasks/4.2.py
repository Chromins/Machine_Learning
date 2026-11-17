
from math import gcd


def reduce_fraction(n, d):
    if d == 0:
        raise ValueError("На ноль делить нельзя!")

    nod = gcd(n, d)
    n, d = n // nod, d // nod

    if d < 0:
        n, d = -n, -d

    return [n, d]


def add_fraction(a, b):
    numerator = a[0] * b[1] + b[0] * a[1]
    denominator = a[1] * b[1]
    return reduce_fraction(numerator, denominator)


def solve(data):
    total = [0, 1]

    for fraction in data:
        total = add_fraction(total, fraction)

    return total


data = [
    [1, 2],
    [1, 3],
    [-1, 6],
    [3, -4],
    [0, 5]
]

print(solve(data))   # [-1, 12]
print(solve([]))     # [0, 1]
print(solve([[84, -30]]))  # [-14, 5]


data = [
    [1, 2],
    [1, 3],
    [-1, 6],
    [3, -4],
    [0, 5]
]
data1 = []

print(solve(data))