#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/10/24 at 15:20:50

@author: jalcibar
"""
import numpy as np
import matplotlib.pyplot as plt


def euler_method(f, y0, x0, xn, n):
    h = (xn - x0) / n
    x = np.linspace(x0, xn, n + 1)
    y = np.zeros(n + 1)
    y[0] = y0

    for i in range(1, n + 1):
        y[i] = y[i - 1] + h * f(x[i - 1], y[i - 1])

    return x, y


# Define the ODE: dy/dx = -y
def f(x, y):
    return -y


# Set parameters
y0 = 1  # initial condition
x0 = 0  # start of interval
xn = 5  # end of interval
n = 100  # number of steps

# Apply Euler's method
x, y_euler = euler_method(f, y0, x0, xn, n)

# Calculate the exact solution
y_exact = np.exp(-x)

# Plot the results
plt.figure()
plt.plot(x, y_exact, label='Exact solution', color='blue')
plt.plot(x, y_euler, label="Euler's method", color='red', linestyle='dashed')
plt.title("Solving ODE dy/dx + y = 0 using Euler's Method")
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()

# Calculate and print the maximum error
max_error = np.max(np.abs(y_euler - y_exact))
print(f"Maximum error: {max_error}")