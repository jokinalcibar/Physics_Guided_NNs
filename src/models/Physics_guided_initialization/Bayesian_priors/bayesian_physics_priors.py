#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/22/24 at 10:51:45

@author: jalcibar
"""

import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

tfd = tfp.distributions
tfpl = tfp.layers


class BNN(tf.keras.Model):
    def __init__(self, input_shape):
        super().__init__()
        self.inp_shape = (input_shape[1],)
        self.inp = input_shape[1]
        self.N = input_shape[0]

        self.dense1 = tfpl.DenseFlipout(units=50, activation='relu', input_shape=self.inp_shape)
        self.dense2 = tfpl.DenseFlipout(units=50, activation='relu')
        self.dense3 = tfpl.DenseFlipout(units=2)
        self.dist_lambda = tfpl.DistributionLambda(lambda t: tfd.Normal(loc=t[..., :1], scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])))

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        x = self.dense3(x)
        return self.dist_lambda(x)

    def get_weights_biases(self):
        return [layer.get_weights() for layer in self.layers if isinstance(layer, tfpl.DenseFlipout)]

    def set_weights_biases(self, weights_biases):
        flipout_layers = [layer for layer in self.layers if isinstance(layer, tfpl.DenseFlipout)]
        for layer, wb in zip(flipout_layers, weights_biases):
            layer.set_weights(wb)



# Set random seed for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# Physcis based data
x_train = np.random.uniform(0, 5, 1000).reshape(-1, 1).astype(np.float32)
y_train = np.exp(-x_train).astype(np.float32)

model = BNN(x_train.shape)
model.compile(optimizer=tf.optimizers.Adam(learning_rate=0.01), loss=lambda y, p_y: -p_y.log_prob(y))
model.fit(x_train, y_train, epochs=1000, verbose=1)

x_test = np.linspace(0, 5, 100).reshape(-1, 1).astype(np.float32)
y_test = np.exp(-x_test)

def evaluate_model(xtest, ytest, mc_iterations=100):
    predictions = []
    aleatoric_variances = []

    for _ in range(mc_iterations):
        pred_distribution = model(xtest)
        predictions.append(pred_distribution.mean().numpy())
        aleatoric_variances.append(pred_distribution.variance().numpy())

    predictions = np.stack(predictions, axis=1)
    aleatoric_variances = np.stack(aleatoric_variances, axis=1)

    # Epistemic uncertainty
    prediction_mean = np.mean(predictions, axis=1)
    epistemic_variance = np.var(predictions, axis=1)

    # Aleatoric uncertainty (average of the model's predicted variances)
    aleatoric_variance = np.mean(aleatoric_variances, axis=1)

    # Total uncertainty (law of total variance)
    total_variance = epistemic_variance + aleatoric_variance

    return {
        'Actual': np.squeeze(ytest),
        'Pred_mean': np.squeeze(prediction_mean),
        'Epistemic': np.squeeze(np.sqrt(epistemic_variance)),
        'Aleatoric': np.squeeze(np.sqrt(aleatoric_variance)),
        'Total_Unc': np.squeeze(np.sqrt(total_variance))
    }


results = evaluate_model(x_test, y_test, mc_iterations=50)
df_pred = pd.DataFrame(results)

# Plot the results
fig, ax = plt.subplots(figsize=(10, 6))
ax.tick_params(labelsize=12)
ax.set_ylabel("Y", fontsize=16)
ax.set_xlabel("X", fontsize=16)
plt.title('Exponential Decay')
plt.plot(x_test, df_pred["Actual"], linestyle='-', color='black', linewidth=1.5, label='Ground Truth')
plt.plot(x_test, df_pred["Pred_mean"], linestyle='-', alpha=0.8, label='Expected Value')
ax.fill_between(x_test.flatten(),
                df_pred['Pred_mean'] - df_pred['Total_Unc'],
                df_pred['Pred_mean'] + df_pred['Total_Unc'],
                color="blue", alpha=0.1, label='Total Uncertainty')
plt.grid(axis='y', linestyle='--', alpha=0.7)
ax.legend(loc='best')
plt.show()


# %%
# Empirical data
x_emp = np.linspace(0, 5, 1000).reshape(-1, 1).astype(np.float32)
y_emp = np.exp(-x_emp)

def transfer_learning(source_model, X_new, y_new, epochs=50, fine_tune_layers=None):
    new_model = BNN(X_new.shape)
    new_model.build(X_new.shape)  # Build the model with the new input shape

    # Transfer weights and biases
    weights_biases = source_model.get_weights_biases()
    new_model.set_weights_biases(weights_biases)

    # Optionally freeze layers or adjust learning rates
    if fine_tune_layers is not None:
        for i, layer in enumerate(new_model.layers):
            if isinstance(layer, tfpl.DenseFlipout):
                layer.trainable = (i in fine_tune_layers)

    new_model.compile(optimizer=tf.optimizers.Adam(learning_rate=0.001), loss=lambda y, p_y: -p_y.log_prob(y))
    new_model.fit(X_new, y_new, epochs=epochs, verbose=1)

    return new_model



# Perform transfer learning
transferred_model = transfer_learning(model, x_emp, y_emp, fine_tune_layers=[1, 2])  # Fine-tune last two layers