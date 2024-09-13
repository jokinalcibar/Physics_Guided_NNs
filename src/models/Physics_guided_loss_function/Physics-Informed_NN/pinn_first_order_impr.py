#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/10/24 at 15:50:24

@author: jalcibar
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Progbar

from Utils.callbacks import *

"""Solving a First-Order ODE --> dy/dx + y = 0
This equation is a simple model of exponential decay, where the rate of change of y(x) is proportional to the negative of y(x). 
The exact solution to this ODE, given the initial condition y(0)=1, is: y(x) = e^-x"""

# Initialize lists to store alpha and beta values
alpha_values = []
beta_values = []
recorded_epochs = []


def build_model():
    model = Sequential([
        Dense(100, activation='relu', input_shape=(1,)),
        Dense(100, activation='relu'),
        Dense(100, activation='relu'),
        Dense(1, activation='linear')
    ])
    return model


def physics_informed_loss(x, y_pred):
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = model(x)
    dy_dx = tape.gradient(y, x)
    physics_loss = dy_dx + y
    return tf.reduce_mean(tf.square(physics_loss))


# Generate training data
x_train = np.random.uniform(0, 2, 100).reshape(-1, 1)
y_train = np.exp(-x_train)

x_train_tensor = tf.convert_to_tensor(x_train, dtype=tf.float32)
y_train_tensor = tf.convert_to_tensor(y_train, dtype=tf.float32)

model = build_model()
optimizer = Adam(learning_rate=0.001)

# Initialize loss weights and normalization factors
alpha = tf.Variable(1.0, dtype=tf.float32)
beta = tf.Variable(1.0, dtype=tf.float32)
data_loss_norm = tf.Variable(1.0, dtype=tf.float32)
physics_loss_norm = tf.Variable(1.0, dtype=tf.float32)

check_path = './best_model_weights.h5'
callbacks = CustomCallbacks(model, optimizer, check_path)

# Training loop
epochs = 6000
steps_per_epoch = 1

start_time = time.time()

for epoch in range(epochs):
    print(f'Epoch {epoch + 1}/{epochs}')
    progbar = Progbar(steps_per_epoch, width=30, verbose=1,
                      stateful_metrics=['loss', 'data_loss', 'phys_loss', 'alpha', 'beta'])

    epoch_loss = 0
    for step in range(steps_per_epoch):
        with tf.GradientTape() as tape:
            y_pred = model(x_train_tensor)

            # Compute losses
            data_loss = tf.reduce_mean(tf.square(y_train - y_pred))
            physics_loss = physics_informed_loss(x_train_tensor, y_pred)

            # Normalize losses
            if epoch == 0 and step == 0:
                data_loss_norm.assign(data_loss)
                physics_loss_norm.assign(physics_loss)

            normalized_data_loss = data_loss / data_loss_norm
            normalized_physics_loss = physics_loss / physics_loss_norm

            # Combine losses with weights
            total_loss = alpha * normalized_data_loss + beta * normalized_physics_loss

        # Compute gradients and update model weights
        gradients = tape.gradient(total_loss, model.trainable_variables + [alpha, beta])
        optimizer.apply_gradients(zip(gradients, model.trainable_variables + [alpha, beta]))

        # Adaptive weighting
        alpha.assign(tf.math.sigmoid(alpha))
        beta.assign(tf.math.sigmoid(beta))

        epoch_loss += total_loss.numpy()

        # Update the progress bar
        progbar.update(step + 1, values=[('loss', total_loss.numpy()),
                                         ('data_loss', normalized_data_loss.numpy()),
                                         ('phys_loss', normalized_physics_loss.numpy()),
                                         ('alpha', alpha.numpy()),
                                         ('beta', beta.numpy())])

    # Average loss for the epoch
    epoch_loss /= steps_per_epoch

    # Apply callback-like functionality
    callbacks.model_checkpoint(epoch, epoch_loss)
    # callbacks.reduce_lr_on_plateau(epoch_loss)
    # if callbacks.early_stopping(epoch, epoch_loss):
    #     break

    # Store alpha and beta values every 100 epochs
    if epoch % 100 == 0:
        alpha_values.append(alpha.numpy())
        beta_values.append(beta.numpy())
        recorded_epochs.append(epoch)

    # Print time every 1000 epochs
    if (epoch + 1) % 1000 == 0:
        elapsed_time = time.time() - start_time
        print(f"\nTime elapsed: {elapsed_time:.2f} seconds")

# After the training loop
final_epoch = epoch + 1  # The actual number of epochs run

# Restore best weights
model.set_weights(callbacks.best_weights)

# Test the trained model
x_test = np.linspace(0, 2, 100).reshape(-1, 1)
y_test = np.exp(-x_test)
y_pred = model.predict(x_test)

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(x_test, y_test, label='Exact Solution $y = e^{-x}$', color='blue')
plt.plot(x_test, y_pred, label='PINN Prediction', color='red', linestyle='dashed')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.title('PINN for solving ODE: dy/dx + y = 0')
plt.show()

# Plot loss weights over time
plt.figure(figsize=(10, 6))
plt.plot(recorded_epochs, alpha_values, label='Alpha (Data Loss Weight)')
plt.plot(recorded_epochs, beta_values, label='Beta (Physics Loss Weight)')
plt.xlabel('Epoch')
plt.ylabel('Weight Value')
plt.legend()
plt.title(f'Evolution of Loss Weights During Training (Total Epochs: {final_epoch})')
plt.show()
