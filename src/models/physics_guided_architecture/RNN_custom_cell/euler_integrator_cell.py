import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import float32, concat, convert_to_tensor
from tensorflow.keras import Sequential
from tensorflow.keras.layers import RNN, Dense, Layer
from tensorflow.keras.optimizers import RMSprop
from tensorflow.python.framework import tensor_shape
import configs.config as cfg

"""da/dN = C(ΔK)^m --> Where, da/dN is the crack growth rate (change in crack length per load cycle)
    ΔK is the stress intensity factor range
    C and m are material constants determined experimentally
    a represents the crack length
    N represents the number of load cycles"""


class EulerIntegratorCell(Layer):
    def __init__(self, C, m, dKlayer, a0=None, units=1, **kwargs):
        super(EulerIntegratorCell, self).__init__(**kwargs)
        self.units = units
        self.C = C
        self.m = m
        self.a0 = a0
        self.dKlayer = dKlayer
        self.state_size = tensor_shape.TensorShape(self.units)
        self.output_size = tensor_shape.TensorShape(self.units)

    def build(self, input_shape, **kwargs):
        self.built = True

    def call(self, inputs, states):
        inputs = convert_to_tensor(inputs)  # current Strain (tension)
        print("**inputs**")
        print(inputs)
        a_tm1 = convert_to_tensor(states)  # previous cell state (previous crack length)
        print("##states##")
        print(a_tm1)
        x_d_tm1 = concat((inputs, a_tm1[0, :]), axis=1)
        dk_t = self.dKlayer(x_d_tm1)  # predicts the stress intensity factor range (ΔK) based on the current strain and previous crack length
        da_t = self.C * (dk_t ** self.m)  # C(ΔK)^m
        a = da_t + a_tm1[0, :]  # This performs the Euler integration step. adds the calculated crack growth (da_t) to the previous crack length (a_tm1) to get the new crack length.
        return a, [a]

    def get_initial_state(self, inputs=None, batch_size=None, dtype=None):
        return self.a0


class Normalization(Layer):
    def __init__(self, S_low, S_up, a_low, a_up, **kwargs):
        super(Normalization, self).__init__(**kwargs)
        self.low_bound_S = S_low
        self.upper_bound_S = S_up
        self.low_bound_a = a_low
        self.upper_bound_a = a_up

    def build(self, input_shape, **kwargs):
        self.built = True

    def call(self, inputs):
        output = (inputs - [self.low_bound_S, self.low_bound_a]) / [(self.upper_bound_S - self.low_bound_S), (self.upper_bound_a - self.low_bound_a)]
        return output


def create_model(C, m, a0, dKlayer, batch_input_shape, return_sequences=False, return_state=False):
    euler = EulerIntegratorCell(C=C, m=m, dKlayer=dKlayer, a0=a0, batch_input_shape=batch_input_shape)
    PINN = RNN(cell=euler, batch_input_shape=batch_input_shape, return_sequences=return_sequences, return_state=return_state)
    model = Sequential()
    model.add(PINN)
    model.compile(loss='mse', optimizer=RMSprop(1e-2))
    return model


if __name__ == "__main__":
    # Paris law coefficients
    [C, m] = [1.5E-11, 3.8]

    # data
    Strain = np.asarray(pd.read_csv(f'{cfg.euler_dataset_path}/Strain.csv'))[:, :, np.newaxis]
    # Strain = np.asarray(pd.read_csv('/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/Code/Physics_Guided_NNs/data/raw/euler_data/Strain.csv'))[:, :, np.newaxis]
    atrain = np.asarray(pd.read_csv(f'{cfg.euler_dataset_path}/atrain.csv'))
    # atrain = np.asarray(pd.read_csv("/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/Code/Physics_Guided_NNs/data/raw/euler_data/atrain.csv"))
    a0 = np.asarray(pd.read_csv(f'{cfg.euler_dataset_path}/a0.csv'))[0, 0] * np.ones((Strain.shape[0], 1))
    # a0 = np.asarray(pd.read_csv('/home/jalcibar/Documents/MGEP Dropbox/Jokin Alcibar Ibarzabal/PhD/Code/Physics_Guided_NNs/data/raw/euler_data/a0.csv'))[0, 0] * np.ones((Strain.shape[0], 1))

    # stress-intensity layer
    dKlayer = Sequential()
    dKlayer.add(Normalization(np.min(Strain), np.max(Strain), np.min(atrain), np.max(atrain)))
    dKlayer.add(Dense(5, activation='tanh'))
    dKlayer.add(Dense(1))

    # weight initialization
    S_range = np.linspace(np.min(Strain), np.max(Strain), 1000)
    a_range = np.linspace(np.min(atrain), np.max(atrain), 1000)[np.random.permutation(np.arange(1000))]
    dK_range = -12.05 + 0.24 * S_range + 760.0 * a_range

    dKlayer.compile(loss='mse', optimizer=RMSprop(1e-2))
    inputs_train = np.transpose(np.asarray([S_range, a_range]))
    dKlayer.fit(inputs_train, dK_range, epochs=100)

    # fitting physics-informed neural network
    model = create_model(C=C, m=m, a0=convert_to_tensor(a0, dtype=float32), dKlayer=dKlayer, batch_input_shape=Strain.shape)
    aPred_before = model.predict_on_batch(Strain)[:, :]
    model.fit(Strain, atrain, epochs=100, steps_per_epoch=1, verbose=1)
    aPred = model.predict_on_batch(Strain)[:, :]

    # plotting predictions
    fig = plt.figure()
    plt.plot([0, 0.05], [0, 0.05], '--k')
    plt.plot(atrain, aPred_before, 'o', label='before training')
    plt.plot(atrain, aPred, 's', label='after training')
    plt.xlabel("actual crack length (m)")
    plt.ylabel("predicted crack length (m)")
    plt.legend(loc='upper center', facecolor='w')
    plt.grid(which='both')
    plt.show()


