#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/14/24 at 18:23:51

@author: jalcibar
"""

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer, RNN, Dense, InputLayer
from tensorflow.keras.models import Sequential


class EulerIntegratorCell(Layer):
    def __init__(self, units=1, **kwargs):
        super(EulerIntegratorCell, self).__init__(**kwargs)
        self.units = units
        self.state_size = tf.TensorShape(self.units)
        self.output_size = tf.TensorShape(self.units)

    def build(self, input_shape):
        self.built = True

    def call(self, inputs, states):
        x, dx = inputs[:, 0:1], inputs[:, 1:2]
        prev_y = states[0]
        dy_dx = -prev_y
        next_y = prev_y + dx * dy_dx
        return tf.concat([next_y, x], axis=-1), [next_y]

    def get_initial_state(self, inputs=None, batch_size=None, dtype=None):
        return [tf.ones((batch_size, self.units), dtype=dtype)]


def create_hybrid_model(rnn_units=1, dense_units=32):
    model = Sequential([
        InputLayer(input_shape=(None, 2)),  # Combined input for x and dx
        RNN(EulerIntegratorCell(rnn_units), return_sequences=True),
        Dense(dense_units, activation='relu'),
        Dense(dense_units, activation='relu'),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')
    return model


# Generate data
x = tf.range(0.05, 5.05, 0.05)
x = tf.reshape(x, (1, -1, 1))
dx = tf.ones_like(x) * 0.05

# Combine x and dx into a single input
combined_input = tf.concat([x, dx], axis=-1)

# Create and train the hybrid model
hybrid_model = create_hybrid_model()
y_analytical = tf.exp(-x)
hybrid_model.fit(combined_input, y_analytical, epochs=1000, verbose=1)
# Generate predictions
y_hybrid = hybrid_model.predict(combined_input)

# Plotting
x_np = tf.squeeze(x).numpy()
y_analytical_np = tf.squeeze(y_analytical).numpy()
y_hybrid_np = tf.squeeze(y_hybrid).numpy()

plt.figure()
plt.plot(x_np, y_analytical_np, label='Analytical Solution', linestyle='--')
plt.plot(x_np, y_hybrid_np, label='Hybrid Model')
plt.title("Comparison of Hybrid Model and Analytical Solution")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()

# Calculate and print the Mean Squared Error
mse = np.mean((y_analytical_np - y_hybrid_np) ** 2)
print(f"Mean Squared Error: {mse}")
