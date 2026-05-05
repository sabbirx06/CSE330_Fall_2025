# =========================================================
# LAB 02 – POLYNOMIAL INTERPOLATION (FULL SOLUTION)
# =========================================================

# -------------------------
# Student Information
# -------------------------
NAME = "YOUR NAME"
ID = "YOUR ID"
SECTION = "YOUR SECTION"


# -------------------------
# Imports
# -------------------------
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# PART 1 – REPRESENTING A POLYNOMIAL
# =========================================================

# -------------------------
# Method 1: Using List
# -------------------------

coeff = [1, 0, 2, 0, 5]   # a0 + a1x + a2x^2 + a3x^3 + a4x^4
n = len(coeff) - 1       # degree

# ---- Polynomial value for a single x ----
x = 6.0
p_x = 0.0

for i in range(len(coeff)):
    p_x += coeff[i] * (x ** i)

# ---- Polynomial values for multiple x ----
x_arr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
p_x_arr = []

for x in x_arr:
    val = 0.0
    for i in range(len(coeff)):
        val += coeff[i] * (x ** i)
    p_x_arr.append(val)


# =========================================================
# PART 1 – METHOD 2: USING A CLASS
# =========================================================

class Polynomial:
    # Constructor
    def __init__(self, coeff):
        self.coeff = coeff
        self.degree = len(coeff) - 1

    # Makes the object callable: p(x)
    def __call__(self, x_arr):
        p_x_arr = np.zeros(len(x_arr))
        for i in range(self.degree + 1):
            p_x_arr += self.coeff[i] * (x_arr ** i)
        return p_x_arr

    # String representation
    def __repr__(self):
        str_ret = f'Polynomial of degree {self.degree}\np(x) = '
        for i in range(self.degree + 1):
            a = self.coeff[i]
            if i == 0:
                str_ret += f'{a}x^{i} '
            else:
                if a >= 0:
                    str_ret += f'+ {a}x^{i} '
                else:
                    str_ret += f'- {-a}x^{i} '
        return str_ret

    # Returns degree
    def get_degree(self):
        return self.degree

    # Returns coefficients
    def get_coeffs(self):
        return self.coeff


# -------------------------
# Test for Polynomial Class
# -------------------------
x_arr = np.array([1, 2, 3, 4, 5])
coeff = np.array([1.0, 0.0, 2.0, 0.0, 5.0])
p = Polynomial(coeff)

results = [8, 89, 424, 1313, 3176]
test = p(x_arr)

np.testing.assert_array_equal(results, test)

print(p)
print("p(x) =", p(x_arr))


# =========================================================
# PART 2 – POLYNOMIAL INTERPOLATION
# VANDERMONDE MATRIX METHOD
# =========================================================

def get_poly(data_x, data_y):
    n_nodes = len(data_x)

    # Create Vandermonde matrix
    X = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        for j in range(n_nodes):
            X[i][j] = data_x[i] ** j

    # Solve for coefficients
    X_inv = np.linalg.pinv(X)
    a = np.dot(X_inv, data_y)

    return Polynomial(a)


# -------------------------
# Test for Interpolation
# -------------------------
data_x = np.array([-3., -2., -1., 0., 1., 3.])
data_y = np.array([-80., -13., 6., 1., 5., 16.])

p = get_poly(data_x, data_y)

x_arr = np.linspace(-3, 3, 100)
y_interp = p(x_arr)

# Plot result
plt.plot(x_arr, y_interp, 'b', label='Interpolated Polynomial')
plt.plot(data_x, data_y, 'g*', label='Data Points')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()
