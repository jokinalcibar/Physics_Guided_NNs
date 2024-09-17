#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/10/24 at 14:17:20

@author: jalcibar
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Progbar
import matplotlib.pyplot as plt

# Step 1: Define the Bayesian Neural Network model
def build_model():
    model = Sequential([
        Dense(64, activation='relu', input_shape=(1,)),
        Dense(32, activation='relu'),
        # Dense(100, activation='relu'),
        Dense(1, activation='linear')
    ])
    return model

# Step 2: Define the physics-informed loss function
def physics_informed_loss(model, x):
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = model(x)
    dy_dx = tape.gradient(y, x)
    physics_loss = dy_dx + y
    return tf.reduce_mean(tf.square(physics_loss))


# Step 3: Generate training data
x_train = np.random.uniform(0, 5, 1000).reshape(-1, 1).astype(np.float32)
y_train = np.exp(-x_train).astype(np.float32)

# Convert to TensorFlow datasets
dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
batch_size = 32
dataset = dataset.shuffle(buffer_size=1000).batch(batch_size)

# Step 4: Build and compile the model
model = build_model()
optimizer = Adam(learning_rate=0.001)

# Training parameters
epochs = 100
steps_per_epoch = len(x_train) // batch_size
progbar = Progbar(steps_per_epoch)

# Custom training loop with Progbar
for epoch in range(epochs):
    print(f"Epoch {epoch + 1}/{epochs}")

    for step, (x_batch, y_batch) in enumerate(dataset):
        with tf.GradientTape() as tape:
            y_pred = model(x_batch)
            data_loss = tf.reduce_mean(tf.square(y_batch - y_pred))
            pde_loss = physics_informed_loss(model, x_batch)
            loss = pde_loss + data_loss

        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        progbar.update(step + 1, [("loss", loss.numpy())])

# Test the trained model
x_test = np.linspace(0, 5, 100).reshape(-1, 1).astype(np.float32)
y_test = np.exp(-x_test)
y_pred = model.predict(x_test)

# Plot the results
plt.figure()
plt.plot(x_test, y_test, label='Exact Solution', color='blue')
# plt.plot(x_train, y_train, label='train', color='orange')
plt.plot(x_test, y_pred, label='PINN Prediction', color='red', linestyle='dashed')
plt.title('Solving ODE dy/dx + y = 0 using PINN Method')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()
