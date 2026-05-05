# =========================================================
# LAB 05 – NEWTON'S DIVIDED DIFFERENCE INTERPOLATION
# =========================================================

# -------------------------
# Imports
# -------------------------
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from numpy.polynomial import Polynomial


# =========================================================
# PART 1 – HERMITE INTERPOLATION (REUSED FROM LAB 04)
# =========================================================

def l(k, x):
    n = len(x)
    x_k = x[k]
    x_copy = np.delete(x, k)

    denominator = np.prod(x_copy - x_k)
    coeff = []

    for i in range(n):
        coeff.append(
            sum([np.prod(c) for c in combinations(x_copy, i)])
            * (-1) ** i / denominator
        )

    coeff.reverse()
    return Polynomial(coeff)


def h(k, x):
    l_k = l(k, x)
    l_k_sqr = l_k ** 2
    m = l_k.deriv(1)(x[k])

    # 1 + 2*x_k*m - 2*m*x
    p = Polynomial([1 + 2*x[k]*m, -2*m])
    return p * l_k_sqr


def h_hat(k, x):
    l_k = l(k, x)
    l_k_sqr = l_k ** 2
    p = Polynomial([-x[k], 1])  # x - x_k
    return p * l_k_sqr


def hermit(x, y, y_prime):
    f = Polynomial([0.0])
    for k in range(len(x)):
        f += y[k] * h(k, x) + y_prime[k] * h_hat(k, x)
    return f


# =========================================================
# PART 2 – NEWTON'S DIVIDED DIFFERENCE
# =========================================================

# Difference rule
difference = lambda y2, y1, x2, x1: (y2 - y1) / (x2 - x1)


# -------------------------
# Task 1: Calculate Divided Differences
# -------------------------
def calc_div_diff(x, y):
    assert len(x) == len(y)

    n = len(x)
    coef = np.zeros((n, n))
    coef[:, 0] = y

    for j in range(1, n):
        for i in range(n - j):
            coef[i][j] = difference(
                coef[i + 1][j - 1],
                coef[i][j - 1],
                x[i + j],
                x[i]
            )

    return coef[0]


# -------------------------
# Test for divided difference
# -------------------------
data_x = [-3., -2., -1., 0., 1., 3., 4.]
data_y = [-60., -80., 6., 1., 45., 30., 16.]

test = calc_div_diff(data_x, data_y)

np.testing.assert_array_equal(
    [-60.0, -20.0, 53.0, -32.833333333333336,
     14.041666666666668, -3.465277777777778,
     0.7232142857142857],
    test
)


# =========================================================
# PART 3 – NEWTON POLYNOMIAL CLASS
# =========================================================

class Newtons_Divided_Differences:
    def __init__(self, differences, data_x):
        self.differences = differences
        self.data_x = data_x

    # n_k(x) = (x - x0)(x - x1)...(x - x_{k-1})
    def n(self, k, x):
        result = 1
        for i in range(k):
            result *= (x - self.data_x[i])
        return result

    def __call__(self, x):
        res = np.zeros(len(x))
        for k in range(len(self.differences)):
            res += self.differences[k] * self.n(k, x)
        return res


# =========================================================
# PART 4 – PLOTTING THE POLYNOMIAL
# =========================================================

data_x = np.array([-5., -1., -0.5, 0.5, 3.5, 7., 9.])
data_y = np.array([-30., -50., 36., 31., 75., 60., 46.])

differences = calc_div_diff(list(data_x), list(data_y))
p = Newtons_Divided_Differences(differences, data_x)

test_x = np.linspace(-7, 10, 50)
test_y = p(test_x)

plt.plot(test_x, test_y)
plt.plot(data_x, data_y, 'ro')
plt.xlabel("x")
plt.ylabel("y")
plt.title("Newton's Divided Difference Interpolation")
plt.show()
