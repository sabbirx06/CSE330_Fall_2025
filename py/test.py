import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import Polynomial

coeff = [2, -1, 3]
p = Polynomial(coeff)
print(p)
x = np.linspace(-2, 2, 100)
y = np.zeros(len(x))

for i in range(len(coeff)):
    y += coeff[i]*(x**i)

plt.plot(x, y)
plt.show()