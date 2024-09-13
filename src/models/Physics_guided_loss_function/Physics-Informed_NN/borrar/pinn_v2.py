#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 12/28/23 at 16:54:30

@author: jalcibar
"""
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from keras.layers import Flatten, GlobalAveragePooling1D, Dropout
from keras.models import Sequential

tfd = tfp.distributions
tfpl = tfp.layers


# %% neural network
class CustomNeuralNetwork:
    def __init__(self, input_shape, params, divergence_fn):
        self.model = Sequential([
            tfpl.Convolution1DReparameterization(
                input_shape=input_shape, filters=params["filter_1D"],
                kernel_size=params["Kernel_size_1D"], activation='relu',
                kernel_prior_fn=tfpl.default_multivariate_normal_fn,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=divergence_fn,
                bias_prior_fn=tfpl.default_multivariate_normal_fn,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=divergence_fn,
            ),
            # MaxPooling1D(pool_size=4),
            Dropout(rate=params["Dropout_1D"]),
            GlobalAveragePooling1D(),
            Flatten(),
            tfpl.DenseReparameterization(
                units=2,  # Outputting mean and variance
                activation=None,
                kernel_prior_fn=tfpl.default_multivariate_normal_fn,
                kernel_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                kernel_divergence_fn=divergence_fn,
                bias_prior_fn=tfpl.default_multivariate_normal_fn,
                bias_posterior_fn=tfpl.default_mean_field_normal_fn(is_singular=False),
                bias_divergence_fn=divergence_fn,
            ),
            tfpl.DistributionLambda(lambda t: tfd.Normal(
                loc=t[..., :1],
                scale=1e-3 + tf.math.softplus(0.05 * t[..., 1:])
            ))
        ])

    def __call__(self, X):
        # Forward pass
        return self.model(X)

    def compute_loss(self, y_true, y_phy, y_pred):
        # neg_log_likelihood = -y_pred.log_prob(y_true)
        neg_log_likelihood = 0. * -y_pred.log_prob(y_phy) + 1 * -y_pred.log_prob(y_true)
        return tf.reduce_mean(neg_log_likelihood)
        # return tf.reduce_mean(tf.square(y_pred - y_true))

    def train_step(self, X, y, y_phy, optimizer):
        with tf.GradientTape() as tape:
            y_pred = self(X)
            loss = self.compute_loss(y, y_phy, y_pred)
            # Add any extra losses (e.g., weight divergences)
            # loss += sum(self.model.losses)
        gradients = tape.gradient(loss, self.model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        return loss

    def train(self, X, y, y_phy, epochs, learning_rate, batch_size, validation_split=0.1):
        # Cast the data to the correct dtype
        X = tf.cast(X, tf.float32)
        y = tf.cast(y, tf.float32)
        y_phy = tf.cast(y_phy, tf.float32)

        # Calculate the number of training samples based on the validation split
        num_samples = X.shape[0]
        train_size = int((1 - validation_split) * num_samples)

        # Shuffle and split the data
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        X, y, y_phy = X.numpy()[indices], y.numpy()[indices], y_phy.numpy()[indices]
        X_train, X_val = X[:train_size], X[train_size:]
        y_train, y_val = y[:train_size], y[train_size:]
        y_phy_train, y_phy_val = y_phy[:train_size], y_phy[train_size:]

        # Convert them back to tf.data.Dataset
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train, y_phy_train)).shuffle(
            buffer_size=1024).batch(batch_size)
        val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val, y_phy_val)).batch(batch_size)
        optimizer = tf.optimizers.Adam(learning_rate)

        history = {'loss': [], 'val_loss': []}  # Initialize history dictionary

        for epoch in range(epochs):
            print(f'Epoch {epoch + 1}/{epochs}')
            progbar = tf.keras.utils.Progbar(target=len(train_dataset), stateful_metrics=['loss', 'val_loss'])

            epoch_loss_avg = tf.keras.metrics.Mean()
            # Batch Training loop
            for step, (batch_X, batch_y, batch_y_phy) in enumerate(train_dataset):
                batch_loss = self.train_step(batch_X, batch_y, batch_y_phy, optimizer)
                epoch_loss_avg.update_state(batch_loss)

                if step == len(train_dataset) - 1:
                    # Validation loop
                    val_loss_avg = tf.keras.metrics.Mean()
                    for val_batch_X, val_batch_y, val_batch_y_phy in val_dataset:
                        y_pred = self(val_batch_X)
                        loss = self.compute_loss(val_batch_y, val_batch_y_phy, y_pred)
                        val_loss_avg.update_state(loss)
                    val_loss = val_loss_avg.result()
                    history['val_loss'].append(val_loss.numpy())

                    progbar.update(step + 1, values=[('loss', epoch_loss_avg.result()), ('val_loss', val_loss)])
                else:
                    progbar.update(step + 1, values=[('loss', epoch_loss_avg.result())])

            # Save the average loss for the epoch
            history['loss'].append(epoch_loss_avg.result().numpy())
        return history

    def evaluate(self, X_test, y_test, y_phy_test):
        # Forward pass on the test data
        y_pred = self(X_test)
        # Compute the loss on the test data
        test_loss = self.compute_loss(y_test, y_phy_test, y_pred)

        # Print or return the evaluation results
        print(f'Test Loss: {test_loss.numpy()}')
        # Optionally return more detailed results
        return test_loss.numpy()


# %% main
if __name__ == "__main__":
    input_shape = (100, 10, 3)  # Replace with the actual input shape

    # Generate random training data
    X_train = tf.random.normal(input_shape)
    y_train = tf.random.normal((100, 1))
    y_physics = tf.random.normal((100, 1))

    params = {"filter_1D": 32, "filter_2D": 16, "filter_3D": 16,
              "Kernel_size_1D": 3, "Kernel_size_2D": 2, "Kernel_size_3D": 2,
              "padding": "same", "Initializer": "GlorotUniform",
              "Dropout_1D": 0.1, "Dropout_2D": 0.05, "Dropout_3D": 0,
              "FC_layer1": 64, "FC_layer2": 32, "epochs": 40, "batch_size": 16, "optimizer": "Adam",
              "learning_rate": 0.001, "betas": (0.8, 0.99), "weight_decay": 1e-6,
              "loss": "gaussian_nll", "n_samples": 200, "prior": "normal"
              }

    divergence_fn = lambda q, p, _: tfd.kl_divergence(q, p) / X_train.shape[0]

    nn = CustomNeuralNetwork(input_shape=X_train.shape[1:], params=params, divergence_fn=divergence_fn)

    history = nn.train(X_train, y_train, y_physics, epochs=10, learning_rate=0.01, batch_size=16)

    nn.evaluate(X_test=X_train, y_test=y_train, y_phy_test=y_physics)

    losses = history['loss']

    # Plot the training losses
    plt.plot(losses)
    plt.title('Model Loss during Training')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.show()

# %% delete

# Training data
inputs = np.array([1, 2, 3, 4, 5])
outputs = np.array([2, 4, 6, 8, 10])

nn = CustomNeuralNetwork()
history = nn.train(inputs, outputs, inputs, epochs=500, learning_rate=0.01, batch_size=1)

# Train the model and save the history
# history = model.fit(inputs, outputs, epochs=1000, batch_size=5, verbose=1)

# Get the losses
# losses = history.history['loss']
losses = history['loss']

# Plot the training losses
plt.plot(losses)
plt.title('Model Loss during Training')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.show()

# Generate predictions
predicted_outputs = nn(inputs)
print(predicted_outputs.mean().numpy().flatten())
print(predicted_outputs.stddev().numpy().flatten())

# Plot the actual vs predicted values
plt.scatter(inputs, outputs, label='Actual')
plt.scatter(inputs, predicted_outputs, label='Predicted', color='r')
plt.title('Actual vs Predicted Outputs')
plt.ylabel('Output')
plt.xlabel('Input')
plt.legend()
plt.show()
