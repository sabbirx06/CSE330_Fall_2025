# =========================================================
# LAB 06 – DIFFERENTIATION & RICHARDSON EXTRAPOLATION
# =========================================================

# -------------------------
# Imports & Settings
# -------------------------
import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import Polynomial
np.set_printoptions(precision=6, formatter={'all': lambda x: f'{x:f}'})


# =========================================================
# PART 1 – NUMERICAL DIFFERENTIATION
# Forward, Backward, Central Difference
# =========================================================

def forward_diff(f, h, x):
    """Forward difference approximation"""
    return (f(x + h) - f(x)) / h


def backward_diff(f, h, x):
    """Backward difference approximation"""
    return (f(x) - f(x - h)) / h


def central_diff(f, h, x):
    """Central difference approximation"""
    return (f(x + h) - f(x - h)) / (2 * h)


def error_1(f, f_prime, h, x):
    """Errors for forward, backward, central difference"""
    Y_correct = f_prime(x)
    f_error = forward_diff(f, h, x) - Y_correct
    b_error = backward_diff(f, h, x) - Y_correct
    c_error = central_diff(f, h, x) - Y_correct
    return f_error, b_error, c_error


# =========================================================
# PART 1 – TESTING DIFFERENTIATION
# =========================================================

fig, ax = plt.subplots()
ax.axhline(y=0, color='k')

p = Polynomial([3.5, 2.0, -10.0, -6.0, 6.0, 3.0])
data = p.linspace(domain=[-2.0, 1.5])
ax.plot(data[0], data[1], label='Function')

p_prime = p.deriv(1)
data2 = p_prime.linspace(domain=[-2.0, 1.5])
ax.plot(data2[0], data2[1], label='Derivative')
ax.legend()


# =========================================================
# PART 1 – COMPARING METHODS FOR DIFFERENT h
# =========================================================

for h in [0.5, 0.09, 0.01]:
    fig, bx = plt.subplots()
    bx.axhline(y=0, color='k')
    x = np.linspace(-2.0, 1.5, 100)

    print(f"h = {h}")
    print("forward =", forward_diff(p, h, 0))
    print("backward =", backward_diff(p, h, 0))
    print("central  =", central_diff(p, h, 0))

    bx.plot(x, forward_diff(p, h, x), label=f'Forward; h={h}')
    bx.plot(x, backward_diff(p, h, x), label=f'Backward; h={h}')
    bx.plot(x, central_diff(p, h, x), label=f'Central; h={h}')
    bx.plot(data2[0], data2[1], label='Actual')
    bx.legend()
    plt.show()


# =========================================================
# PART 1 – ERROR VS STEP SIZE
# =========================================================

fig, bx = plt.subplots()
bx.axhline(y=0, color='k')
h = 10 ** (np.linspace(0, 500) / -100)

err = error_1(p, p_prime, h, 2.0)
bx.plot(h, err[0], label='Forward')
bx.plot(h, err[1], label='Backward')
bx.plot(h, err[2], label='Central')
bx.invert_xaxis()
bx.legend()
plt.show()


# =========================================================
# PART 2 – RICHARDSON EXTRAPOLATION
# =========================================================

def dh(f, h, x1):
    """Central difference derivative"""
    return (f(x1 + h) - f(x1 - h)) / (2 * h)


def dh1(f, h, x1):
    """Richardson extrapolated derivative"""
    d_h = dh(f, h, x1)
    d_h2 = dh(f, h / 2, x1)
    return (4 * d_h2 - d_h) / 3


def error_2(f, h, x):
    """Error for dh and dh1"""
    f_prime = f.deriv(1)
    Y_actual = f_prime(x)
    return dh(f, h, x) - Y_actual, dh1(f, h, x) - Y_actual


# =========================================================
# PART 2 – TESTING RICHARDSON
# =========================================================

def draw_graph(f, ax, domain=[-10, 10], label=None):
    data = f.linspace(domain=domain)
    ax.plot(data[0], data[1], label=label)


fig, ax = plt.subplots()
ax.axhline(y=0, color='k')

p = Polynomial([3.0, 4.0, -14.0, -10.0, 3.0, 1.5])
p_prime = p.deriv(1)

draw_graph(p, ax, [-2.5, 2.0], 'Function')
draw_graph(p_prime, ax, [-2.5, 2.0], 'Derivative')
ax.legend()
plt.show()


# =========================================================
# PART 2 – RICHARDSON vs ACTUAL
# =========================================================

fig, ax = plt.subplots()
ax.axhline(y=0, color='k')
draw_graph(p_prime, ax, [-2.5, 2.0], 'Actual')

h = 1.5
x = np.linspace(-2.5, 2.0, 100)
ax.plot(x, dh1(p, h, x), label='Richardson; h=1.5')

h = 0.1
x = np.linspace(-2.5, 2.0, 100)
ax.plot(x, dh1(p, h, x), label='Richardson; h=0.1')

ax.legend()
plt.show()


# =========================================================
# PART 2 – ERROR VS h (RICHARDSON)
# =========================================================

fig, ax = plt.subplots()
ax.axhline(y=0, color='k')

h = 10 ** (np.linspace(0, 500) / -100)
e1, e2 = error_2(p, h, 2.0)

ax.plot(h, e1, label='dh')
ax.plot(h, e2, label='dh1')
ax.invert_xaxis()
ax.legend()
plt.show()


# =========================================================
# DAILY EVALUATION
# =========================================================

fig, ax = plt.subplots()
ax.axhline(y=0, color='k')

p = Polynomial(np.tanh([0, 1, -22]))
print("dh(p, 0.01, -1) =", dh(p, 0.01, -1))
print("dh1(p, 0.01, 0) =", dh1(p, 0.01, 0))
print("dh1(p, 0.01, 32) =", dh1(p, 0.01, 32))

x = np.linspace(-2.5, 2.0, 1000)
ax.plot(x, dh1(p, 0.1, x), label='Richardson; h=0.1')

p = p.deriv(1)
ax.plot(x, dh1(p, 0.1, x), label='Richardson on derivative')
ax.legend()
plt.show()
