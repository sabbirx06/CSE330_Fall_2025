# =========================================================
# LAB 03 – LAGRANGE POLYNOMIAL INTERPOLATION (FULL SOLUTION)
# =========================================================

# -------------------------
# Imports & Settings
# -------------------------
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=6, formatter={'all': lambda x: f'{x:f}'})


# =========================================================
# PART 1 – LAGRANGE POLYNOMIAL CLASS
# =========================================================

class Lagrange_Polynomial:
    def __init__(self, data_x, data_y):
        """
        Constructor:
        - Checks if data_x and data_y have equal length
        - Stores nodes
        - Determines polynomial degree
        """
        assert len(data_x) == len(data_y), "The lengths of data_x and data_y need to be equal"
        self.data_x = data_x
        self.data_y = data_y
        self.degree = len(data_x) - 1

    def __repr__(self):
        """
        String representation (for printing)
        """
        strL = f"LagrangePolynomial of order {self.degree}\n"
        strL += "p(x) = "
        for i in range(len(self.data_y)):
            if self.data_y[i] == 0:
                continue
            elif self.data_y[i] >= 0:
                strL += f"+ {self.data_y[i]}*l_{i}(x) "
            else:
                strL += f"- {-self.data_y[i]}*l_{i}(x) "
        return strL

    # -------------------------
    # Lagrange basis function l_k(x)
    # -------------------------
    def l(self, k, x):
        """
        Computes the k-th Lagrange basis polynomial
        l_k(x) = Π (x - x_j) / (x_k - x_j), j ≠ k
        """
        l_k = 1
        for j in range(len(self.data_x)):
            if j != k:
                l_k *= (x - self.data_x[j]) / (self.data_x[k] - self.data_x[j])
        return l_k

    # -------------------------
    # Callable polynomial p(x)
    # -------------------------
    def __call__(self, x):
        """
        Evaluates the Lagrange polynomial at x
        x can be a scalar or numpy array
        """
        p_x = 0
        for k in range(len(self.data_x)):
            p_x += self.data_y[k] * self.l(k, x)
        return p_x


# =========================================================
# PART 2 – TEST CASE 1 (From Lab Instructions)
# =========================================================

data_x = np.array([-3.5, -2.231, -1.152, -0.5, 0.198, 0.785, 1.6])
data_y = np.array([4.0, 1.193, 6.156, 2.0, 1.803, 2.558, 0.0])

p = Lagrange_Polynomial(data_x, data_y)

print(p)               # __repr__()
print("p(0) =", p(0))  # __call__()

# Plot interpolation
x_arr = np.linspace(-3.5, 1.6, 100)
p_x_arr = p(x_arr)

plt.plot(x_arr, p_x_arr)
plt.plot(data_x, data_y, 'ro')
plt.legend(['interpolated', 'node points'], loc='lower right')
plt.title('Lagrange Polynomial')
plt.xlabel('x')
plt.ylabel('y')
plt.show()


# =========================================================
# PART 3 – DAILY EVALUATION (SECOND TEST CASE)
# =========================================================

data_x = np.array([-1, -17, 22])
data_y = np.array([12, 380, 380])

p = Lagrange_Polynomial(data_x, data_y)

print(p)
print("p(0) =", p(0))
print("p(24) =", p(24))
print("p(-19) =", p(-19))

# Plot interpolation
x_arr = np.linspace(-20, 25, 1000)
p_x_arr = p(x_arr)

plt.plot(x_arr, p_x_arr)
plt.plot(data_x, data_y, 'ro')
plt.plot(0, p(0), 'bo')
plt.plot(24, p(24), 'bo')
plt.plot(-19, p(-19), 'bo')
plt.legend(['interpolated', 'node points'], loc='lower right')
plt.title('Lagrange Polynomial')
plt.xlabel('x')
plt.ylabel('y')
plt.show()
