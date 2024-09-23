import math

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from IPython.display import clear_output
from matplotlib import cm


def ode_solve(z0, t0, t1, f):
    """
    Simplest Euler ODE initial value solver
    """
    h_max = 0.05
    n_steps = math.ceil(tf.reduce_max(tf.abs(t1 - t0) / h_max).numpy())

    h = (t1 - t0) / n_steps
    t = t0
    z = z0

    for i_step in range(n_steps):
        z = z + h * f(z, t)
        t = t + h
    return z


class ODEF(tf.keras.Model):
    def call(self, z, t):
        raise NotImplementedError

    @tf.function
    def forward_with_grad(self, z, t, grad_outputs):
        with tf.GradientTape() as tape:
            tape.watch([z, t])
            out = self(z, t)

        gradients = tape.gradient(out, [z, t] + self.trainable_variables, output_gradients=grad_outputs)
        adfdz, adfdt, *adfdp = gradients

        batch_size = tf.shape(z)[0]
        if adfdp is not None:
            adfdp = tf.expand_dims(tf.concat([tf.reshape(p_grad, [-1]) for p_grad in adfdp], axis=0), 0)
            adfdp = tf.tile(adfdp, [batch_size, 1]) / tf.cast(batch_size, tf.float32)
        if adfdt is not None:
            adfdt = tf.tile(tf.expand_dims(adfdt, 0), [batch_size, 1]) / tf.cast(batch_size, tf.float32)

        return out, adfdz, adfdt, adfdp

    def flatten_parameters(self):
        return tf.concat([tf.reshape(p, [-1]) for p in self.trainable_variables], axis=0)


@tf.custom_gradient
class ODEAdjoint:
    def __init__(self, func):
        self.func = func  # Store the dynamics function

    @staticmethod
    def call(ctx, z0, t, flat_parameters, func):
        assert isinstance(func, ODEF)
        bs, *z_shape = z0.shape
        time_len = tf.size(t)

        z = tf.TensorArray(tf.float32, size=time_len)
        z = z.write(0, z0)

        for i_t in tf.range(time_len - 1):
            z0 = ode_solve(z0, t[i_t], t[i_t + 1], func)
            z = z.write(i_t + 1, z0)

        z = z.stack()
        return z

    @staticmethod
    def grad(dy, variables=None):
        pass


class ODEAdjoint(tf.keras.layers.Layer):
    def __init__(self, func):
        super(ODEAdjoint, self).__init__()
        assert isinstance(func, ODEF)
        self.func = func

    @tf.function
    def call(self, z0, t):
        t0 = t[0]
        t1 = t[-1]

        def ode_func(t, z):
            return self.func(z, t)

        solution = tf.keras.experimental.ode.odeint(ode_func, z0, t)
        return solution

    @tf.custom_gradient
    def forward_with_grad(self, z0, t):
        solution = self.call(z0, t)

        def grad(dLdz):
            with tf.GradientTape() as tape:
                tape.watch([z0, t])
                solution = self.call(z0, t)

            gradients = tape.gradient(solution, [z0, t] + self.func.trainable_variables, output_gradients=dLdz)
            dLdz0, dLdt, *dLdp = gradients

            return dLdz0, dLdt, tf.concat([tf.reshape(p, [-1]) for p in dLdp], axis=0)

        return solution, grad



class NeuralODE(tf.keras.Model):
    def __init__(self, func):
        super(NeuralODE, self).__init__()
        self.func = func

    def call(self, z0, t=tf.constant([0., 1.]), return_whole_sequence=False):
        t = tf.cast(t, z0.dtype)  # Convert t to the dtype of z0
        z = ODEAdjoint.apply(z0, t, self.func.flatten_parameters(), self.func)

        if return_whole_sequence:
            return z
        else:
            return z[-1]

class TestODEF(ODEF):
    def __init__(self, A, B, x0):
        super(TestODEF, self).__init__()
        self.A = tf.keras.layers.Dense(2, use_bias=False)
        self.A.build((None, 2))  # Build the layer with input shape (None, 2)
        self.A.set_weights([A.numpy()])  # Set the weights directly

        self.B = tf.keras.layers.Dense(2, use_bias=False)
        self.B.build((None, 2))
        self.B.set_weights([B.numpy()])

        self.x0 = tf.Variable(initial_value=x0.numpy(), trainable=True)

    def call(self, x, t):
        xTx0 = tf.reduce_sum(x * self.x0, axis=1, keepdims=True)
        dxdt = tf.sigmoid(xTx0) * self.A(x - self.x0) + tf.sigmoid(-xTx0) * self.B(x + self.x0)
        return dxdt


class NNODEF(ODEF):
    def __init__(self, in_dim, hid_dim, time_invariant=False):
        super(NNODEF, self).__init__()
        self.time_invariant = time_invariant

        if time_invariant:
            self.lin1 = tf.keras.layers.Dense(hid_dim)
        else:
            self.lin1 = tf.keras.layers.Dense(hid_dim, input_shape=(in_dim + 1,))
        self.lin2 = tf.keras.layers.Dense(hid_dim)
        self.lin3 = tf.keras.layers.Dense(in_dim)
        self.elu = tf.keras.layers.ELU()

    def call(self, x, t):
        if not self.time_invariant:
            x = tf.concat([x, tf.expand_dims(t, -1)], axis=-1)

        h = self.elu(self.lin1(x))
        h = self.elu(self.lin2(h))
        out = self.lin3(h)
        return out


def to_np(x):
    return x.numpy()


def plot_trajectories(obs=None, times=None, trajs=None, save=None, figsize=(16, 8)):
    plt.figure(figsize=figsize)
    if obs is not None:
        if times is None:
            times = [None] * len(obs)
        for o, t in zip(obs, times):
            o, t = to_np(o), to_np(t)
            for b_i in range(o.shape[1]):
                plt.scatter(o[:, b_i, 0], o[:, b_i, 1], c=t[:, b_i, 0], cmap=cm.plasma)

    if trajs is not None:
        for z in trajs:
            z = to_np(z)
            plt.plot(z[:, 0, 0], z[:, 0, 1], lw=1.5)
        if save is not None:
            plt.savefig(save)
    plt.show()


def conduct_experiment(ode_true, ode_trained, n_steps, name, plot_freq=10):
    # Create data
    z0 = tf.constant([[0.6, 0.3]], dtype=tf.float32)

    t_max = 6.29 * 5
    n_points = 200

    index_np = np.arange(0, n_points, 1, dtype=np.int32)
    index_np = np.hstack([index_np[:, None]])
    times_np = np.linspace(0, t_max, num=n_points)
    times_np = np.hstack([times_np[:, None]])

    times = tf.convert_to_tensor(times_np[:, :, None], dtype=tf.float32)
    obs = ode_true(z0, times, return_whole_sequence=True)
    obs = obs + tf.random.normal(obs.shape) * 0.01

    # Get trajectory of random timespan
    min_delta_time = 1.0
    max_delta_time = 5.0
    max_points_num = 32

    def create_batch():
        t0 = np.random.uniform(0, t_max - max_delta_time)
        t1 = t0 + np.random.uniform(min_delta_time, max_delta_time)

        idx = sorted(np.random.permutation(index_np[(times_np > t0) & (times_np < t1)])[:max_points_num])

        obs_ = tf.gather(obs, idx)
        ts_ = tf.gather(times, idx)
        return obs_, ts_

    # Train Neural ODE
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

    @tf.function
    def train_step(obs_, ts_):
        with tf.GradientTape() as tape:
            z_ = ode_trained(obs_[0], ts_, return_whole_sequence=True)
            loss = tf.reduce_mean(tf.square(z_ - obs_))

        gradients = tape.gradient(loss, ode_trained.trainable_variables)
        optimizer.apply_gradients(zip(gradients, ode_trained.trainable_variables))
        return loss

    for i in range(n_steps):
        obs_, ts_ = create_batch()
        loss = train_step(obs_, ts_)

        if i % plot_freq == 0:
            z_p = ode_trained(z0, times, return_whole_sequence=True)
            plot_trajectories(obs=[obs], times=[times], trajs=[z_p])
            clear_output(wait=True)
            print(f"Step {i}, Loss: {loss.numpy()}")


# Assuming TestODEF, NNODEF, and NeuralODE classes have been converted as per previous instructions

# Create the true ODE
A = tf.constant([[-0.1, -0.5], [0.5, -0.1]], dtype=tf.float32)
B = tf.constant([[0.2, 1.], [-1, 0.2]], dtype=tf.float32)
x0 = tf.constant([[-1., 0.]], dtype=tf.float32)

func = TestODEF(A, B, x0)
ode_true = NeuralODE(func)

# Create the ODE to be trained
func = NNODEF(2, 16, time_invariant=True)
ode_trained = NeuralODE(func)

# Run the experiment
conduct_experiment(ode_true, ode_trained, 90, "comp", plot_freq=30)
