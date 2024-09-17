import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_probability as tfp
import configs.config as cfg

tfd = tfp.distributions
tfpl = tfp.layers

# Set random seed for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# Generate training data
x_train = np.random.uniform(0, 5, 1000).reshape(-1, 1).astype(np.float32)
y_train = np.exp(-x_train).astype(np.float32)

# Generate test data
x_test = np.linspace(0, 5, 100).reshape(-1, 1).astype(np.float32)
y_test = np.exp(-x_test)


class PhysicsInformedBNN(tf.keras.Model):
    def __init__(self, input_shape, alpha=0.4, beta=0.3, rho=0.3):
        super().__init__()
        self.loss_tracker = tf.keras.metrics.Mean(name='loss')
        self.inp_shape = (input_shape[1],)
        self.inp = input_shape[1]
        self.N = input_shape[0]
        self.alpha = alpha
        self.beta = beta
        self.rho = rho

        # Define prior and posterior functions
        def prior(kernel_size, bias_size=0, dtype=None):
            n = kernel_size + bias_size
            return tf.keras.Sequential([
                tfp.layers.VariableLayer(n, dtype=dtype),
                tfp.layers.DistributionLambda(lambda t: tfd.Independent(
                    tfd.Normal(loc=t, scale=1),
                    reinterpreted_batch_ndims=1)),
            ])

        def posterior(kernel_size, bias_size=0, dtype=None):
            n = kernel_size + bias_size
            c = np.log(np.expm1(1.))
            return tf.keras.Sequential([
                tfp.layers.VariableLayer(2 * n, dtype=dtype),
                tfp.layers.DistributionLambda(lambda t: tfd.Independent(
                    tfd.Normal(loc=t[..., :n],
                               scale=1e-5 + tf.nn.softplus(c + t[..., n:])),
                    reinterpreted_batch_ndims=1)),
            ])


        # self.dense1 = tfpl.DenseVariational(units=50, make_prior_fn=prior, make_posterior_fn=posterior,
        #                                     kl_weight=1 / self.inp, activation='relu', input_shape=self.inp_shape)
        # self.dense2 = tfpl.DenseVariational(units=50, make_prior_fn=prior, make_posterior_fn=posterior,
        #                                     kl_weight=1 / self.inp, activation='relu')
        # self.dense3 = tfpl.DenseVariational(units=1, make_prior_fn=prior, make_posterior_fn=posterior,
        #                                     kl_weight=1 / self.inp)
        # self.dist_lambda = tfpl.DistributionLambda(lambda t: tfd.Normal(loc=t, scale=1e-3))

        self.dense1 = tfpl.DenseFlipout(units=50, activation='relu', input_shape=self.inp_shape)
        self.dense2 = tfpl.DenseFlipout(units=50, activation='relu')
        self.dense3 = tfpl.DenseFlipout(units=2)
        self.dist_lambda = tfpl.DistributionLambda(lambda t: tfd.Normal(loc=t[..., :1], scale=1e-3 + tf.math.softplus(0.01 * t[..., 1:])))

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        x = self.dense3(x)
        return self.dist_lambda(x)

    def unpack_x_y_sample_weight(self, data):

        if isinstance(data, list):
            data = tuple(data)
        if not isinstance(data, tuple):
            return (data, None, None)
        elif len(data) == 1:
            return (data[0], None, None)
        elif len(data) == 2:
            return (data[0], data[1], None)
        elif len(data) == 3:
            return (data[0], data[1], data[2])
        else:
            error_msg = (
                "Data is expected to be in format `x`, `(x,)`, `(x, y)`, "
                "or `(x, y, sample_weight)`, found: {}"
            ).format(data)
            raise ValueError(error_msg)

    def train_step(self, data):
        x, y, sample_weight = self.unpack_x_y_sample_weight(data)

        # Run forward pass.
        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(x, y, y_pred, sample_weight)

        self._validate_target_and_loss(y, loss)
        # Run backwards pass.
        # self.optimizer.minimize(loss, self.trainable_variables, tape=tape)
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        return self.compute_metrics(x, y, y_pred, sample_weight)

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None):
        # Negative Log Likelihood
        nll = -tf.reduce_mean(y_pred.log_prob(y))

        # KL Divergence
        kl = sum(self.losses) / self.N

        # Physics ODE exponential decay: dy/dx + y = 0
        with tf.GradientTape() as physics_tape:
            physics_tape.watch(x)
            y_pred_mean = self(x, training=True).mean()
        dy_dx = physics_tape.gradient(y_pred_mean, x)
        physics_loss = tf.reduce_mean(tf.square(dy_dx + y_pred_mean))

        # Total loss
        total_loss = self.alpha * nll + self.beta * kl + self.rho * physics_loss

        self.loss_tracker.update_state(total_loss)

        return total_loss

    def reset_metrics(self):
        self.loss_tracker.reset_states()

    @property
    def metrics(self):
        return [self.loss_tracker]


# Create and compile the model
model = PhysicsInformedBNN(x_train.shape, alpha=0.4, beta=0.4, rho=0.2)
model.compile(optimizer=tf.optimizers.Adam(learning_rate=0.01))
model.build(input_shape=(None, 1))
model.summary()

# Define Callbacks
model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=cfg.checkpoint_path,
    save_weights_only=True,
    monitor='loss',
    mode='min',
    verbose=1,
    save_best_only=True)

reduce_lr_on_plateau = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='loss',
    factor=0.5,
    min_lr=1e-5,
    patience=200,
    min_delta=1e-9,
    verbose=1,
    mode='min')

early_stopping_callback = tf.keras.callbacks.EarlyStopping(
    monitor='loss',
    patience=1500,  # Number of epochs with no improvement after which training will be stopped
    verbose=1,
    mode='min',
    min_delta=1e-9,  # Minimum change to qualify as an improvement
    restore_best_weights=True)

callbacks = [reduce_lr_on_plateau, model_checkpoint_callback, early_stopping_callback]

# Call the model to build it
model.build(input_shape=(None, 1))
model.summary()

# Train the model
history = model.fit(x_train, y_train, epochs=1500, verbose=1, callbacks=callbacks,)

model.load_weights(cfg.checkpoint_path)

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
ax.set_ylabel("Capacity (Ah)", fontsize=16)
ax.set_xlabel("Cycles", fontsize=16)
plt.title('Degradation')
plt.plot(x_test, df_pred["Actual"], linestyle='-', color='black', linewidth=1.5, label='Ground Truth')
plt.plot(x_test, df_pred["Pred_mean"], linestyle='-', alpha=0.8, label='Expected Value')
ax.fill_between(x_test.flatten(),
                df_pred['Pred_mean'] - df_pred['Total_Unc'],
                df_pred['Pred_mean'] + df_pred['Total_Unc'],
                color="blue", alpha=0.1, label='Total Uncertainty')
plt.grid(axis='y', linestyle='--', alpha=0.7)
ax.legend(loc='best')
plt.show()


