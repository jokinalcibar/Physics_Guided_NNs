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

tfd = tfp.distributions
tfpl = tfp.layers


def build_bayesian_model(input_shape, x_train_shape):
    kl_divergence_function = lambda q, p, _: tfd.kl_divergence(q, p) / tf.cast(1000, dtype=tf.float32)

    # kernel_size: the number of parameters in the dense weight matrix
    # def prior(kernel_size, bias_size, dtype=None):
    #     n = kernel_size + bias_size
    #     # Independent Normal Distribution
    #     return lambda t: tfd.Independent(tfd.Normal(loc=tf.zeros(n, dtype=dtype),
    #                                                 scale=1),
    #                                      reinterpreted_batch_ndims=1)

    def prior(dtype, shape, name, trainable, add_variable_fn):
        distribution = tfd.Normal(loc=0 * tf.ones(shape, dtype),
                                  scale=1.5 * tf.ones(shape, dtype))
        batch_ndims = tf.size(distribution.batch_shape_tensor())

        distribution = tfd.Independent(distribution,
                                       reinterpreted_batch_ndims=batch_ndims)
        return distribution

    def posterior(kernel_size, bias_size, dtype=None):
        n = kernel_size + bias_size
        return Sequential([
            tfpl.VariableLayer(tfpl.IndependentNormal.params_size(n), dtype=dtype),
            tfpl.IndependentNormal(n)
        ])

    model = Sequential([

        tfpl.DenseFlipout(
            units=16, activation='relu', input_shape=input_shape,
            kernel_prior_fn=tfpl.default_multivariate_normal_fn,
            kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
            kernel_divergence_fn=kl_divergence_function,
            bias_prior_fn=tfpl.default_multivariate_normal_fn,
            bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
            bias_divergence_fn=kl_divergence_function
        ),
        tfpl.DenseFlipout(
            units=16, activation='relu',
            kernel_prior_fn=tfpl.default_multivariate_normal_fn,
            kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
            kernel_divergence_fn=kl_divergence_function,
            bias_prior_fn=tfpl.default_multivariate_normal_fn,
            bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
            bias_divergence_fn=kl_divergence_function
        ),
        tfpl.DenseFlipout(
            units=1,
            kernel_prior_fn=tfpl.default_multivariate_normal_fn,
            kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
            kernel_divergence_fn=kl_divergence_function,
            bias_prior_fn=tfpl.default_multivariate_normal_fn,
            bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
            bias_divergence_fn=kl_divergence_function
        ),

        # tfpl.DenseVariational(units=16,
        #                       input_shape=input_shape,
        #                       make_prior_fn=prior,
        #                       make_posterior_fn=posterior,
        #                       kl_weight=1 / x_train_shape,
        #                       kl_use_exact=True,
        #                       activation='relu'),
        #
        # tfpl.DenseVariational(units=32,
        #                       make_prior_fn=prior,
        #                       make_posterior_fn=posterior,
        #                       kl_weight=1 / x_train_shape,
        #                       kl_use_exact=True,
        #                       activation='relu'
        #                       ),
        # tfpl.DenseVariational(units=1,
        #                       make_prior_fn=prior,
        #                       make_posterior_fn=posterior,
        #                       kl_use_exact=True,
        #                       kl_weight=1 / x_train_shape
        #                       ),
        #     tfpl.DistributionLambda(lambda t: tfd.Normal(loc=t[..., :1],
        #                                                  scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])))
    ])

    def neg_loglik(y_true, y_pred):
        return -y_pred.log_prob(y_true)

    def custom_loss(y_true, y_pred):
        x = y_true[:, 0:1]
        y_true = y_true[:, 1]
        with tf.GradientTape() as tape:
            tape.watch(x)
            y_pred = model(x)

        dy_dx = tape.gradient(y_pred, x)
        phy_loss = tf.reduce_mean(tf.square(dy_dx + y_pred))
        mse_loss = tf.reduce_mean(tf.square(y_true - y_pred))

        return 0.2 * mse_loss + 0.8 * phy_loss

    # model.compile(loss=neg_loglik, optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))
    model.compile(loss=custom_loss, optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))

    return model



# Step 3: Generate training data
x_train = np.random.uniform(0, 5, 100).reshape(-1, 1).astype(np.float32)
y_train = np.exp(-x_train).astype(np.float32)
# Combine x_train and y_train
xy_train = np.hstack((x_train, y_train))

# Step 4: Build and compile the model
model = build_bayesian_model(input_shape=(1,), x_train_shape=x_train.shape[0])

history = model.fit(
    x_train,
    xy_train,
    batch_size=16,
    epochs=2000,
    validation_split=0.2,
    verbose=True)

# Step 5: Test the trained model
x_test = np.linspace(0, 5, 100).reshape(-1, 1).astype(np.float32)
y_test = np.exp(-x_test)

y_pred = model.predict(x_test)

# Plot the results
plt.figure()
plt.plot(x_test, y_test, label='Exact Solution', color='blue')
plt.plot(x_test, y_pred, label='PINN Prediction', color='red', linestyle='dashed')
plt.title('Solving ODE dy/dx + y = 0 using PINN Method')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()

# %%
# mc_iterations = 50
# predictions = []
# aleatoric_stds = []
#
# for _ in range(mc_iterations):
#     pred_distribution = model(x_test)
#     predictions.append(pred_distribution.mean().numpy())
#     aleatoric_stds.append(pred_distribution.stddev().numpy())
#
# predictions = np.stack(predictions, axis=1)
# aleatoric_std = np.stack(aleatoric_stds, axis=1)
#
# # Epistemic uncertainty
# prediction_mean = np.mean(predictions, axis=1)
# epistemic = np.std(predictions, axis=1)
#
# # Aleatoric uncertainty (average of the model's predicted variances)
# aleatoric = np.mean(aleatoric_std, axis=1)
#
# # Total uncertainty (law of total variance)
# total_std = 0 * epistemic + 0 * aleatoric
#
# # Plot the results
# plt.figure()
# plt.plot(x_test, y_test, label='Exact Solution', color='blue')
# plt.plot(x_test, prediction_mean, label='BPINN Prediction', color='red', linestyle='dashed')
# plt.fill_between(x_test.flatten(),
#                  prediction_mean.flatten() - 2 * total_std.flatten(),
#                  prediction_mean.flatten() + 2 * total_std.flatten(),
#                  color='red', alpha=0.2, label='95% Confidence Interval')
# plt.title('Solving ODE dy/dx + y = 0 using BPINN Method')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.legend()
# plt.grid(True)
# plt.show()
