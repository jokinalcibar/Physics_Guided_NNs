import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import convert_to_tensor
from tensorflow.keras import Sequential
from tensorflow.keras.layers import RNN, Layer
from tensorflow.keras.optimizers import RMSprop
from tensorflow.python.framework import tensor_shape


class EulerIntegratorCell(Layer):
    def __init__(self, units=1, **kwargs):
        super(EulerIntegratorCell, self).__init__(**kwargs)
        self.units = units
        self.state_size = tensor_shape.TensorShape(self.units)
        self.output_size = tensor_shape.TensorShape(self.units)

    def build(self, input_shape, **kwargs):
        self.built = True

    def call(self, inputs, states):
        # For exponential decay, dy/dx = -y
        prev_y = convert_to_tensor(states[0])  # previous cell state
        dx = convert_to_tensor(inputs)  # step size
        # Euler method: y_next = y + dx * (dy/dx)
        dy_dx = -prev_y
        next_y = prev_y + dx * dy_dx
        return next_y, [next_y]

    def get_initial_state(self, inputs=None, batch_size=None, dtype=None):
        return [tf.ones((batch_size, self.units), dtype=dtype)]  # y0 = 1


def create_model(return_sequences=True, return_state=False):
    euler = EulerIntegratorCell(1)
    PINN = RNN(cell=euler, return_sequences=return_sequences, return_state=return_state)
    model = Sequential()
    model.add(PINN)
    model.compile(loss='mse', optimizer=RMSprop(learning_rate=0.01))
    return model



if __name__ == "__main__":
    # Generate x values
    x = tf.range(0.05, 5.05, 0.05)
    x = tf.reshape(x, (1, -1, 1))  # Shape: (batch_size, time_steps, features)
    y_analytical = tf.exp(-x)

    # Compute step sizes (dx)
    dx = tf.ones_like(x) * 0.05

    # Run the model
    model = create_model()
    y_pred = model(dx)

    # Convert to numpy for easier handling
    x_np = tf.squeeze(x).numpy()
    y_pred = tf.squeeze(y_pred).numpy()

    # Print results
    for i in range(len(x_np)):
        print(f"x: {x_np[i]:.2f}, y: {y_pred[i]:.6f}")

    # Compare with analytical solution
    plt.figure()
    plt.plot(x_np, y_pred, label='Euler Method')
    plt.plot(x_np, tf.squeeze(y_analytical), label='Analytical Solution')
    plt.title("Solving ODE dy/dx + y = 0 using PINN Method")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.show()

