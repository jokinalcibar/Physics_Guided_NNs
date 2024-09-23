#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/10/24 at 14:17:20

@author: jalcibar
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Input, Layer
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Progbar
import matplotlib.pyplot as plt
import time

# @tf.keras.saving.register_keras_serializable()
# class ActivityRegularizationLayer(Layer):
#     def call(self, inputs):
#         self.add_loss(1e-2 * tf.reduce_sum(inputs))
#         return inputs

def create_model():
    inputs = tf.keras.Input(shape=(1,))
    x = tf.keras.layers.Dense(64, activation="relu")(inputs)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation='linear')(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)

model = create_model()

# Instantiate an optimizer.
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
# Instantiate a loss function.
mse_loss = tf.keras.losses.MeanSquaredError()
# Prepare the metrics
train_mse_metric = tf.keras.metrics.MeanSquaredError()
val_mae_metric = tf.keras.metrics.MeanAbsoluteError()

# Prepare the training dataset.
np.random.seed(0)  # for reproducibility
x_data = np.random.uniform(0, 5, 1000).reshape(-1, 1).astype(np.float32)
y_data = np.exp(-x_data) * np.sin(2 * np.pi * x_data).astype(np.float32)

# Split the data into training and validation sets
val_split = 0.05  # 20% for validation
val_size = int(len(x_data) * val_split)

x_train, x_val = x_data[:-val_size], x_data[-val_size:]
y_train, y_val = y_data[:-val_size], y_data[-val_size:]

# Prepare the training dataset
batch_size = 32
train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_dataset = train_dataset.shuffle(buffer_size=len(x_train)).batch(batch_size)

# Prepare the validation dataset
val_dataset = tf.data.Dataset.from_tensor_slices((x_val, y_val))
val_dataset = val_dataset.batch(batch_size)

def physics_informed_loss(model, x):
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = model(x)
    dy_dx = tape.gradient(y, x)
    physics_loss = dy_dx + y  # Example physics constraint: dy/dx + y = 0
    return tf.reduce_mean(tf.square(physics_loss))

@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        y_pred = model(x, training=True)
        data_loss = tf.reduce_mean(tf.square(y - y_pred))
        pde_loss = physics_informed_loss(model, x)
        total_loss = data_loss + pde_loss
    grads = tape.gradient(total_loss, model.trainable_weights)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))
    train_mse_metric.update_state(y, y_pred)
    return total_loss

@tf.function
def val_step(x, y):
    y_pred = model(x, training=False)
    val_mae_metric.update_state(y, y_pred)

epochs = 1000
for epoch in range(epochs):
    print("\nStart of epoch %d" % (epoch,))
    start_time = time.time()

    # Iterate over the batches of the dataset.
    for step, (x_batch_train, y_batch_train) in enumerate(train_dataset):
        loss_value = train_step(x_batch_train, y_batch_train)

        # Log every 200 batches.
        if step % 100 == 0:
            print(
                "Training loss (for one batch) at step %d: %.4f"
                % (step, float(loss_value))
            )
            print("Seen so far: %d samples" % ((step + 1) * batch_size))

    # Display metrics at the end of each epoch.
    train_acc = train_mse_metric.result()
    print("Training acc over epoch: %.4f" % (float(train_acc),))

    # Reset training metrics at the end of each epoch
    train_mse_metric.reset_states()

    # Run a validation loop at the end of each epoch.
    for x_batch_val, y_batch_val in val_dataset:
        val_step(x_batch_val, y_batch_val)

    val_acc = val_mae_metric.result()
    val_mae_metric.reset_states()
    print("Validation acc: %.4f" % (float(val_acc),))
    print("Time taken: %.2fs" % (time.time() - start_time))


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



# %%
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
