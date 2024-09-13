#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/10/24 at 18:05:01

@author: jalcibar
"""

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Progbar

tfd = tfp.distributions
tfpl = tfp.layers

# Define the divergence function for KL divergence
kl_divergence_function = lambda q, p, _: tfd.kl_divergence(q, p) / tf.cast(1000, dtype=tf.float32)


# Step 1: Define the Bayesian Neural Network model
# def build_bayesian_model(input_shape):
#     model = Sequential([
#         tfpl.DenseReparameterization(
#             units=100, activation='relu', input_shape=input_shape,
#             kernel_prior_fn=tfpl.default_multivariate_normal_fn,
#             kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
#             kernel_divergence_fn=kl_divergence_function,
#             bias_prior_fn=tfpl.default_multivariate_normal_fn,
#             bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
#             bias_divergence_fn=kl_divergence_function
#         ),
#         tfpl.DenseReparameterization(
#             units=100, activation='relu',
#             kernel_prior_fn=tfpl.default_multivariate_normal_fn,
#             kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
#             kernel_divergence_fn=kl_divergence_function,
#             bias_prior_fn=tfpl.default_multivariate_normal_fn,
#             bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
#             bias_divergence_fn=kl_divergence_function
#         ),
#         tfpl.DenseReparameterization(
#             units=2,
#             kernel_prior_fn=tfpl.default_multivariate_normal_fn,
#             kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
#             kernel_divergence_fn=kl_divergence_function,
#             bias_prior_fn=tfpl.default_multivariate_normal_fn,
#             bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
#             bias_divergence_fn=kl_divergence_function
#         ),
#         tfpl.DistributionLambda(lambda t: tfd.Normal(loc=t[..., :1],
#             scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])))
#     ])
#     return model

def build_bayesian_model(input_shape):
    # kernel_size: the number of parameters in the dense weight matrix
    def prior(kernel_size, bias_size, dtype=None):
        n = kernel_size + bias_size
        # Independent Normal Distribution
        return lambda t: tfd.Independent(tfd.Normal(loc=tf.zeros(n, dtype=dtype),
                                                    scale=1),
                                         reinterpreted_batch_ndims=1)

    def posterior(kernel_size, bias_size, dtype=None):
        n = kernel_size + bias_size
        return Sequential([
            tfpl.VariableLayer(tfpl.IndependentNormal.params_size(n), dtype=dtype),
            tfpl.IndependentNormal(n)
        ])
    model = Sequential([
        tfpl.DenseVariational(
            units=100,
            make_prior_fn=prior,
            make_posterior_fn=posterior,
            kl_weight=1/x_train.shape[0],
            activation='relu',
            input_shape=input_shape
        ),
        tfpl.DenseVariational(
            units=100,
            make_prior_fn=prior,
            make_posterior_fn=posterior,
            kl_weight=1/x_train.shape[0],
            activation='relu'
        ),
        tfpl.DenseVariational(
            units=2,
            make_prior_fn=prior,
            make_posterior_fn=posterior,
            kl_weight=1/x_train.shape[0]
        ),
        tfpl.DistributionLambda(lambda t: tfd.Normal(loc=t[..., :1],
                                                     scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])))
    ])
    return model


# Step 2: Define the physics-informed loss function
# @tf.function
def physics_informed_loss(model, x):
    with tf.GradientTape() as tape:
        tape.watch(x)
        y_dist = model(x)
        y = y_dist.mean()
    dy_dx = tape.gradient(y, x)

    # Physics-informed loss (PDE constraint): dy/dx + y = 0
    physics_loss = dy_dx + y
    return tf.reduce_mean(tf.square(physics_loss))


# Step 3: Generate training data
x_train = np.random.uniform(0, 2, 100).reshape(-1, 1).astype(np.float32)
y_train = np.exp(-x_train).astype(np.float32)

# Convert to TensorFlow datasets
dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
batch_size = 32
dataset = dataset.shuffle(buffer_size=1000).batch(batch_size)

# Step 4: Build and compile the model
model = build_bayesian_model((1,))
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
            data_loss = -tf.reduce_mean(y_pred.log_prob(y_batch))
            pde_loss = physics_informed_loss(model, x_batch)
            loss = pde_loss + data_loss

        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        progbar.update(step + 1, [("loss", loss.numpy())])

# Step 5: Test the trained model
x_test = np.linspace(0, 5, 100).reshape(-1, 1).astype(np.float32)
y_test = np.exp(-x_test)

mc_iterations = 100
predictions = []
aleatoric_stds = []

for _ in range(mc_iterations):
    pred_distribution = model(x_test)
    predictions.append(pred_distribution.mean().numpy())
    aleatoric_stds.append(pred_distribution.stddev().numpy())

predictions = np.stack(predictions, axis=1)
aleatoric_std = np.stack(aleatoric_stds, axis=1)

# Epistemic uncertainty
prediction_mean = np.mean(predictions, axis=1)
epistemic = np.std(predictions, axis=1)

# Aleatoric uncertainty (average of the model's predicted variances)
aleatoric = np.mean(aleatoric_std, axis=1)

# Total uncertainty (law of total variance)
total_std = epistemic + 0 * aleatoric

# Plot the results
plt.figure()
plt.plot(x_test, y_test, label='Exact Solution', color='blue')
plt.plot(x_test, prediction_mean, label='BPINN Prediction', color='red', linestyle='dashed')
plt.fill_between(x_test.flatten(),
                 total_std.flatten() - 2 * total_std.flatten(),
                 total_std.flatten() + 2 * total_std.flatten(),
                 color='red', alpha=0.2, label='95% Confidence Interval')
plt.title('Solving ODE dy/dx + y = 0 using BPINN Method')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()
