import numpy as np


def load_data(path):
    with np.load(path) as f:
        x_train, y_train = f["x_train"], f["y_train"]
        x_test, y_test = f["x_test"], f["y_test"]
        return (x_train, y_train), (x_test, y_test)

def one_hot_encoding(labels, dimensions = 10):
    one_hot_labels = labels[..., None] == np.arange(dimensions)[None]

    return one_hot_labels.astype(np.float64)

def relu(x):
    return (x >= 0) * x

def relu2deriv(output):
    return output >= 0

def softmax(z):
    # Numerically stable implementation of softmax

    """ Subtract np.max to ensure that all numbers are between [0, 1] without
        changing final probabilities.
    """
    shifted_z = z - np.max(z, axis=-1, keepdims=True)

    exp_z = np.exp(shifted_z)

    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

def main():
    seed = 42
    rng = np.random.default_rng(seed)
    (x_train, y_train), (x_test, y_test) = load_data("mnist.npz")
    indices = rng.permuation(len(x_train))

    # Hyperparameters
    lr = 0.005
    epochs = 20
    hidden_size = 100
    pixels_per_img = 784
    num_labels = 10
    val_size = 10_000
    epsilon = 1e-15
    num_filters = 8
    kernel_size = 3
    stride = 1
    padding = 0
    pool_size = 2
    pool_stride = 2



if __name__ == __main__:
    main()

