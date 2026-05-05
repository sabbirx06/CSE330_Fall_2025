# =========================================================
# LAB 04 – HERMITE INTERPOLATION (FULL SOLUTION)
# =========================================================

# -------------------------
# Imports
# -------------------------
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from numpy.polynomial import Polynomial


# =========================================================
# PART 1 – LAGRANGE BASIS FUNCTION l_k(x)
# =========================================================

def l(k, x):
    n = len(x)
    assert k < len(x)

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


# =========================================================
# PART 2 – HERMITE BASIS FUNCTION h_k(x)
# =========================================================
# h_k(x) = (1 + 2x_k l'_k(x_k) - 2 l'_k(x_k) x) l_k(x)^2

def h(k, x):
    l_k = l(k, x)
    l_k_sqr = l_k ** 2

    # derivative of l_k
    l_k_prime = l_k.deriv(1)

    # value of derivative at x_k
    m = l_k_prime(x[k])

    # polynomial: 1 + 2*x_k*m - 2*m*x
    coeff = [1 + 2 * x[k] * m, -2 * m]
    p = Polynomial(coeff)

    return p * l_k_sqr


# -------------------------
# Test for h(k, x)
# -------------------------
x = [3, 5, 7, 9]
k = 2
h_test = h(k, x)
h_result = Polynomial([-2.5, 0.5]) * (l(k, x) ** 2)

assert Polynomial.has_samecoef(h_result, h_test)
assert h_result == h_test


# =========================================================
# PART 3 – HERMITE BASIS FUNCTION ĥ_k(x)
# =========================================================
# ĥ_k(x) = (x - x_k) l_k(x)^2

def h_hat(k, x):
    l_k = l(k, x)
    l_k_sqr = l_k ** 2

    # polynomial: x - x_k
    coeff = [-x[k], 1]
    p = Polynomial(coeff)

    return p * l_k_sqr


# -------------------------
# Test for h_hat(k, x)
# -------------------------
x = [3, 5, 7, 9]
k = 2
h_test = h_hat(k, x)
h_result = Polynomial([-7, 1]) * (l(k, x) ** 2)

assert Polynomial.has_samecoef(h_result, h_test)
assert h_result == h_test


# =========================================================
# PART 4 – HERMITE INTERPOLATION POLYNOMIAL
# =========================================================
# p(x) = Σ [ f(x_k) h_k(x) + f'(x_k) ĥ_k(x) ]

def hermit(x, y, y_prime):
    assert len(x) == len(y)
    assert len(y) == len(y_prime)

    f = Polynomial([0.0])

    for k in range(len(x)):
        f += y[k] * h(k, x) + y_prime[k] * h_hat(k, x)

    return f


# =========================================================
# PART 5 – TESTING & PLOTTING
# =========================================================

pi = np.pi
x = np.array([0.0, pi/8.0, pi, 4.0*pi/2.0])
y = np.array([0.0, 1.0, 0.0, -1.0])
y_prime = np.array([1.0, 0.0, 1.0, 0.0])

# -------- Plot 1 --------
n = 1
f3 = hermit(x[:n+1], y[:n+1], y_prime[:n+1])
data = f3.linspace(n=50, domain=[-3, 3])
test_x = np.linspace(-10, 10, 50)
test_y = np.sin(test_x)

plt.plot(data[0], data[1])
plt.plot(test_x, test_y)
plt.show()

# -------- Plot 2 --------
n = 2
f5 = hermit(x[:n+1], y[:n+1], y_prime[:n+1])
data = f5.linspace(n=100, domain=[-0.85, 2.5])
test_x = np.linspace(-5*pi, 5*pi, 100)
test_y = np.sin(test_x)

plt.plot(test_x, test_y)
plt.plot(data[0], data[1])
plt.show()

# -------- Plot 3 --------
n = 3
f7 = hermit(x[:n+1], y[:n+1], y_prime[:n+1])
data = f7.linspace(n=50, domain=[-0.45, 3.3])
test_x = np.linspace(-6*pi, 6*pi, 50)
test_y = np.sin(test_x)

plt.plot(data[0], data[1])
plt.plot(test_x, test_y)
plt.show()

# -------- Plot 4 --------
x = np.array([0.0, 1.0, 2.0])
y = np.array([1.0, 2.71828183, 54.59815003])
y_prime = np.array([0.0, 5.43656366, 218.39260013])

f7 = hermit(x, y, y_prime)
data = f7.linspace(n=50, domain=[-0.7, 2.45])
test_x = np.linspace(-0.5, 2.2, 50)
test_y = np.exp(test_x**2)

plt.plot(data[0], data[1])
plt.plot(test_x, test_y)
plt.show()

# -------- Plot 5 --------
x = np.array([1.0, 3.0, 5.0])
y = np.array([5.0, 1.0, 5.0])
y_prime = np.array([-4.0, 0.0, 4.0])

f7 = hermit(x, y, y_prime)
data = f7.linspace(n=50, domain=[-11, 10.5])
test_x = np.linspace(-10, 10, 50)
test_y = (test_x - 3) ** 2 + 1

plt.plot(data[0], data[1])
plt.plot(test_x, test_y)
plt.show()
