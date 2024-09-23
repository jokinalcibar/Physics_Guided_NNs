import matplotlib.pyplot as plt
import tensorflow as tf

plt.style.use('seaborn-v0_8-paper')

from tfdiffeq import odeint
from tfdiffeq import plot_phase_portrait, plot_vector_field, plot_results
#
# NUM_SAMPLES = 1000
# device = 'cpu:0'  # These experiments do not require the GPU. Normally, 'gpu:0' if tf.test.is_gpu_available() else 'cpu:0' should be used.
#
# # Force Float 64
# tf.keras.backend.set_floatx('float64')
#
#
# class LotkaVoltera(tf.keras.Model):
#
#     def __init__(self, a, b, c, d, **kwargs):
#         super().__init__(**kwargs)
#
#         self.a, self.b, self.c, self.d = a, b, c, d
#
#     @tf.function
#     def call(self, t, y):
#         # y = [R, F]
#         r, f = tf.unstack(y)
#
#         dR_dT = self.a * r - self.b * r * f
#         dF_dT = -self.c * f + self.d * r * f
#
#         return tf.stack([dR_dT, dF_dT])
#
#
# t = tf.linspace(0., 10., num=NUM_SAMPLES)
# initial_states = tf.convert_to_tensor([1, 1], dtype=tf.float64)
#
# a = 1.5
# b = 1
# c = 3
# d = 1
#
# with tf.device(device):
#     result = odeint(LotkaVoltera(a, b, c, d), initial_states, t)
#
# print("Finished integrating ! Result shape : ", result.shape)
#
# lims = [0, 5]
# plot_phase_portrait(LotkaVoltera(a, b, c, d), xlabel='Rabbit', ylabel='Wolf', xlims=[0, 7], ylims=lims)
# plt.show()
# plot_vector_field(result, xlabel='Rabbit', ylabel='Wolf')
# plt.show()
# plot_results(t, result, labels=['Rabbit', 'Fox'])
# plt.show()
#
#
# # %%
#
# class LotkaVolteraTrainable(tf.keras.Model):
#
#     def __init__(self, a, b, c, d, **kwargs):
#         super().__init__(**kwargs)
#
#         self.a, self.c = a, c
#
#         self.eqn = tf.keras.Sequential([
#             tf.keras.layers.Dense(32, activation=tf.nn.swish, input_shape=(2,)),
#             tf.keras.layers.Dense(32, activation=tf.nn.swish, ),
#             tf.keras.layers.Dense(32, activation=tf.nn.swish),
#             tf.keras.layers.Dense(2, activation='relu', )
#         ])
#
#     @tf.function
#     def call(self, t, y):
#         # y = [R, F]
#         r, f = tf.unstack(y)
#
#         # Neural ODE component
#         n_out = self.eqn(tf.reshape(y, [1, 2]))  # [1, 2] -> [1, 2]
#         pred1 = n_out[0, 0]
#         pred2 = n_out[0, 1]
#
#         dR_dT = self.a * r - pred1
#         dF_dT = -self.c * f + pred2
#
#         return tf.stack([dR_dT, dF_dT])
#
#
# t_train = tf.linspace(0., 2., num=30)  # Train for just 2 seconds of input
# initial_states_train = tf.convert_to_tensor([1, 1], dtype=tf.float64)
#
# a = 1.5
# b = 1
# c = 3
# d = 1
#
# # Lets see the ground truth sample
#
# with tf.device(device):
#     result_train = odeint(LotkaVoltera(a, b, c, d), initial_states_train, t_train)
#
# print("Finished integrating ! Result shape : ", result_train.shape)
#
# plot_results(t_train, result_train, labels=['Rabbit', 'Fox'])
# plt.show()
#
# # %% Train a model
# # We pretrain the model for a few epochs to reduce the loss quickly, and then
# # retrain the model using BFGS to reduce the loss to a small enough tolerance (say 10^-6).
#
# epochs = 100
# initial_learning_rate = 0.01
# decay_steps = 100
# decay_rate = 0.5
#
# with tf.device(device):
#     model = LotkaVolteraTrainable(a, b, c, d)
#
#     learning_rate = tf.keras.optimizers.schedules.ExponentialDecay(
#         initial_learning_rate, decay_steps, decay_rate, staircase=False,
#     )
#
#     optimizer = tf.keras.optimizers.Adam(learning_rate)
#
#     print("Computing ground truth...")
#     y_real = odeint(LotkaVoltera(a, b, c, d), initial_states_train, t_train)
#
#     print("Ground truth shape :", y_real.shape)
#
#     for epoch in range(epochs):
#         print(f"Epoch {epoch + 1}")
#
#         with tf.GradientTape() as tape:
#             preds = odeint(model, initial_states_train, t_train)
#             loss = tf.reduce_mean(tf.square(y_real - preds), axis=1)
#
#         grads = tape.gradient(loss, model.trainable_variables)
#         optimizer.apply_gradients(zip(grads, model.trainable_variables))
#
#         print("Loss :", loss.numpy().mean())
#         print("LR :", learning_rate(optimizer.iterations).numpy())
#         print()

# import tensorflow as tf
# import tensorflow_probability as tfp
#
# # %%
# class ODEF(tf.keras.Model):
#     def call(self, t, y):
#         # Define your ODE function here
#         pass
#
#
# class NeuralODE(tf.keras.Model):
#     def __init__(self, func):
#         super(NeuralODE, self).__init__()
#         assert isinstance(func, ODEF)
#         self.func = func
#
#     def call(self, y0, t, return_whole_sequence=False):
#         def ode_func(t, y):
#             return self.func(t, y)
#
#         solution = tfp.math.ode.BDF().solve(
#             ode_fn=ode_func,
#             initial_time=t[0],
#             initial_state=y0,
#             solution_times=t
#         )
#
#         if return_whole_sequence:
#             return solution.states
#         else:
#             return solution.states[-1]
#
#
# # Usage example
# class ODEFunc(ODEF):
#     def __init__(self):
#         super(ODEFunc, self).__init__()
#         self.net = tf.keras.Sequential([
#             tf.keras.layers.Dense(50, activation='tanh'),
#             tf.keras.layers.Dense(2)
#         ])
#
#     def call(self, t, y):
#         return self.net(y)
#
#
# func = ODEFunc()
# model = NeuralODE(func)
#
# # Example usage
# batch_size = 10
# y0 = tf.random.normal((batch_size, 2))
# t = tf.linspace(0., 1., 10)
#
# output = model(y0, t)
# print(output.shape)  # Should be (batch_size, 2)
#
# output_seq = model(y0, t, return_whole_sequence=True)
# print(output_seq.shape)  # Should be (10, batch_size, 2)

#%%
import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output


class ODEF(tf.keras.Model):
    def call(self, t, y):
        # Define your ODE function here
        pass


class TestODEF(ODEF):
    def __init__(self, A, B, x0):
        super(TestODEF, self).__init__()
        self.A = tf.keras.layers.Dense(2, use_bias=False)
        self.A.build((None, 2))
        self.A.set_weights([A])
        self.B = tf.keras.layers.Dense(2, use_bias=False)
        self.B.build((None, 2))
        self.B.set_weights([B])
        self.x0 = tf.Variable(x0)

    def call(self, t, x):
        xTx0 = tf.reduce_sum(x * self.x0, axis=1, keepdims=True)
        dxdt = tf.sigmoid(xTx0) * self.A(x - self.x0) + tf.sigmoid(-xTx0) * self.B(x + self.x0)
        return dxdt


class NNODEF(ODEF):
    def __init__(self, in_dim, hid_dim, time_invariant=False):
        super(NNODEF, self).__init__()
        self.time_invariant = time_invariant

        self.lin1 = tf.keras.layers.Dense(hid_dim)
        self.lin2 = tf.keras.layers.Dense(hid_dim)
        self.lin3 = tf.keras.layers.Dense(in_dim)

    def call(self, t, x):
        if not self.time_invariant:
            x = tf.concat([x, tf.ones_like(x[:, :1]) * t], axis=-1)

        h = tf.nn.elu(self.lin1(x))
        h = tf.nn.elu(self.lin2(h))
        out = self.lin3(h)
        return out


class NeuralODE(tf.keras.Model):
    def __init__(self, func):
        super(NeuralODE, self).__init__()
        self.func = func

    def call(self, y0, t, return_whole_sequence=False):
        # Ensure t is a 1-D tensor
        t = tf.reshape(t, [-1])

        solution = tfp.math.ode.BDF().solve(
            ode_fn=self.func,
            initial_time=t[0],
            initial_state=y0,
            solution_times=t
        )

        if return_whole_sequence:
            return solution.states
        else:
            return solution.states[-1]


def plot_trajectories(obs=None, times=None, trajs=None, save=None, figsize=(16, 8)):
    plt.figure(figsize=figsize)
    if obs is not None:
        if times is None:
            times = [None] * len(obs)
        for o, t in zip(obs, times):
            o, t = o.numpy(), t.numpy()
            for b_i in range(o.shape[1]):
                plt.scatter(o[:, b_i, 0], o[:, b_i, 1], c=t[:, b_i, 0], cmap=plt.cm.plasma)

    if trajs is not None:
        for z in trajs:
            z = z.numpy()
            plt.plot(z[:, 0, 0], z[:, 0, 1], lw=1.5)
        if save is not None:
            plt.savefig(save)
    plt.show()


def conduct_experiment(ode_true, ode_trained, n_steps, name, plot_freq=10):
    # Create data
    z0 = tf.constant([[0.6, 0.3]], dtype=tf.float32)

    t_max = 6.29 * 5
    n_points = 200

    times = tf.linspace(0., t_max, n_points)
    times_2d = tf.expand_dims(times, -1)
    obs = ode_true(z0, times, return_whole_sequence=True)
    obs = obs + tf.random.normal(obs.shape) * 0.01

    # Get trajectory of random timespan
    min_delta_time = 1.0
    max_delta_time = 5.0
    max_points_num = 32

    def create_batch():
        t0 = tf.random.uniform([], 0, t_max - max_delta_time)
        t1 = t0 + tf.random.uniform([], min_delta_time, max_delta_time)

        mask = (times > t0) & (times < t1)
        idx = tf.where(mask)[:max_points_num]
        idx = tf.random.shuffle(idx)[:max_points_num]

        obs_ = tf.gather(obs, idx[:, 0])
        ts_ = tf.gather(times, idx[:, 0])
        return obs_, ts_

    # Train Neural ODE
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

    @tf.function
    def train_step(obs_, ts_):
        with tf.GradientTape() as tape:
            z_ = ode_trained(obs_[0:1], ts_, return_whole_sequence=True)
            loss = tf.reduce_mean(tf.square(z_ - obs_))

        grads = tape.gradient(loss, ode_trained.trainable_variables)
        optimizer.apply_gradients(zip(grads, ode_trained.trainable_variables))
        return loss

    for i in range(n_steps):
        obs_, ts_ = create_batch()
        loss = train_step(obs_, ts_)

        if i % plot_freq == 0:
            z_p = ode_trained(z0, times, return_whole_sequence=True)
            plot_trajectories(obs=[obs], times=[times_2d], trajs=[z_p])
            clear_output(wait=True)
            print(f"Step {i}, Loss: {loss.numpy()}")


# Run the experiment
A = tf.constant([[-0.1, -0.5], [0.5, -0.1]], dtype=tf.float32)
B = tf.constant([[0.2, 1.], [-1, 0.2]], dtype=tf.float32)
x0 = tf.constant([[-1., 0.]], dtype=tf.float32)

func_true = TestODEF(A, B, x0)
ode_true = NeuralODE(func_true)

func_trained = NNODEF(2, 16, time_invariant=True)
ode_trained = NeuralODE(func_trained)

conduct_experiment(ode_true, ode_trained, 90, "comp", plot_freq=30)


# %%

import tensorflow as tf
import tensorflow_probability as tfp
import matplotlib.pyplot as plt
import numpy as np


class ODEFunc(tf.keras.Model):
    def __init__(self):
        super(ODEFunc, self).__init__()
        self.net = tf.keras.Sequential([
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(2)
        ])

    def call(self, t, y):
        t_repeated = tf.repeat(t, y.shape[0])
        t_y = tf.concat([t_repeated[:, tf.newaxis], y], axis=-1)
        return self.net(t_y)


class NeuralODE(tf.keras.Model):
    def __init__(self, func):
        super(NeuralODE, self).__init__()
        self.func = func

    def call(self, initial_state, evaluation_times):
        solution = tfp.math.ode.BDF().solve(
            self.func,
            initial_time=evaluation_times[0],
            initial_state=initial_state,
            solution_times=evaluation_times
        )
        return solution.states

# Generate spiral data
def generate_spiral_data(n_points=100, noise=0.1):
    theta = np.linspace(0, 4*np.pi, n_points)
    r = theta + np.random.randn(n_points) * noise
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.stack([x, y], axis=1).astype(np.float32)


# Generate data
data = generate_spiral_data()
times = np.linspace(0, 4*np.pi, len(data)).astype(np.float32)

# Create and compile the model
ode_func = ODEFunc()
model = NeuralODE(ode_func)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.1)


# Training step
@tf.function
def train_step(batch_times, batch_data):
    with tf.GradientTape() as tape:
        predictions = model(batch_data[0:1], batch_times)
        loss = tf.reduce_mean(tf.square(predictions - batch_data))

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss


# Training loop
n_epochs = 1
for epoch in range(n_epochs):
    loss = train_step(times, data)
    if epoch % 1 == 0:
        print(f'Epoch {epoch}, Loss: {loss.numpy()}')

# Generate predictions
predictions = model(data[0:1], times)

# Plotting
plt.figure(figsize=(12, 5))

plt.subplot(121)
plt.title('Data and Neural ODE Predictions')
plt.scatter(data[:, 0], data[:, 1], label='Data', alpha=0.5)
plt.plot(predictions[:, 0, 0], predictions[:, 0, 1], 'r-', label='Neural ODE')
plt.legend()
plt.xlabel('x')
plt.ylabel('y')

plt.subplot(122)
plt.title('Trajectories over time')
plt.plot(times, data[:, 0], 'b.', label='Data x', alpha=0.5)
plt.plot(times, data[:, 1], 'g.', label='Data y', alpha=0.5)
plt.plot(times, predictions[:, 0, 0], 'r-', label='ODE x')
plt.plot(times, predictions[:, 0, 1], 'm-', label='ODE y')
plt.legend()
plt.xlabel('Time')
plt.ylabel('Value')

plt.tight_layout()
plt.show()

print("Final loss:", loss.numpy())