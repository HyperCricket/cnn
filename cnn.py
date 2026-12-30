import matplotlib.pylot as plt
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

def conv_forward(x, kernels, bias, stride=1, padding=0):
    """Slides each learnable kernel across every image in the mini-batch, comuting a dot product at each valid position + a bias"""
    """

    x:          (N (Batch Size), C (Channels) , H (Height), W (Width))
    kernels:    (F (Number of Filters), C, KH (Kernel Height), KW (Kernel Width)) 
    bias:       (F,)
    """

    N, C, H, W = x.shape
    F, _, KH, KW = kernels.shape

    out_h = (H + 2 * padding - KH) // stride + 1
    out_w = (W + 2 * padding - KW) // stride + 1

    # Add zeros around H and W only (never around N or C)
    if padding > 0:
        x_pad = np.pad(
            x,
                ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )
    else:
        x_pad = x

    out = np.zeros((N, F, out_h, out_w), dtype=x.dtype)

    for n in range(N):
        for f in range(F):
            for y in range(out_h):
                y_start = y * stride
                y_end = y_start + KH
                for x_pos in range(out_w):
                    x_start = x_pos * stride
                    x_end = x_start + KW

                    patch = x_pad[n, :, y_start:y_end, x_start:x_end]
                    out[n, f, y, x_pos] = np.sum(patch * kernels[f]) + bias[f]

    cache = (x, kernels, bias, stride, padding)
    return out, cache 

def conv_backward(dout, cache):
    """Reverses conv_forward using the chain rule. Given the upstream gradient dout, and the cache saved during the forward pass, it computes 3 gradients:
    - dbias: How much the loss changes with respect to each filter's bias
    - dkernels: How much the loss changes with respect to each kernel weights_fc
    - dx: How much the loss changes with respect to the input image/feature map

    dout: (N, F, out_h, out_w)
    cache: (x, kernels, bias, stride, padding)
    """
    x, kernels, bias, stride, padding = cache
    N, C, H, W = x.shape
    F, _, KH, KW = kernels.shape
    _, _, out_h, out_w = dout.shape

    if padding > 0:
        x_pad = np.pad(
            x,
            ((0,0), (0,0), (padding, padding), (padding, padding)),
            mode="constant",
        )
    else:
        x_pad = x

    dx_pad = np.zeros_like(x_pad)
    dkernels = np.zeros_like(kernels)
    dbias = np.sum(dout, axis = (0, 2, 3))

    for n in range(N):
        for f in range(F):
            for y in range(out_h):
                y_start = y * stride
                y_end = y_start + KH
                for x_pos in range(out_w):
                    x_start = x_pos * stride
                    x_end = x_start + KW

                    patch = x_pad[n, :, y_start:y_end, x_start:x_end]
                    grad = dout[n, f, y, x_pos]

                    dkernels[f] += patch * grad
                    dx_pad[n, :, y_start:y_end, x_start:x_end] += kernels[f] * grad
    # Remove padding from dx_pad so dx matches the original input shape (N, C, H, W)
    if padding > 0:
        dx = dx_pad[:, :, padding:-padding, padding:-padding]
    else:
        dx = dx_pad

    return dx, dkernels, dbias

def maxpool_forward(x, pool_size=2, pool_stride=2):
    """For each image n and feature map c, it slides a pool_size^2 window across the grid and keeps only the largest value in each window.

    x: (N, C, H, W)
    """
    N, C, H, W = x.shape

    out_h = (H - pool_size) // pool_stride + 1
    out_w = (W - pool_size) // pool_stride + 1

    out = np.zeros((N, C, out_h, out_w), dtype=x.dtype)

    for n in range(N):
        for c in range(C):
            for y in range(out_h):
                y_start = y * pool_stride
                y_end = y_start + pool_size
                for x_pos in range(out_w):
                    x_start = x_pos * pool_stride
                    x_end = x_start + pool_size

                    patch = x[n, c, y_start:y_end, x_start:x_end]
                    out[n, c, y, x_pos] = np.max(patch)

    cache = (x, pool_size, pool_stride)
    return out, cache

def maxpool_backward(dout, cache):
    """During backprop, the gradient for a window flows only to the pixel that won the max in the forward pass; every other pixel in that window gets 0.

    dout: (N, C, out_h, out_w)
    cache: (x, pool_size, pool_stride) (from maxpool_forward)
    """

    x, pool_size, pool_stride = cache
    N, C, H, W = x.shape
    _, _, out_h, out_w = dout.shape

    dx = np.zeros_like(x)

    for n in range(N):
        for c in range(C):
            for y in range(out_h):
                y_start = y * pool_stride
                y_end = y_start + pool_size
                for x_pos in range(out_w):
                    x_start = x_pos * pool_stride
                    x_end = x_pos + pool_size

                    patch = x[n, c, y_start:y_end, x_start:x_end]
                    # Find the (row, col) position of the max val inside this window
                    max_y, max_x = np.unravel_index(np.argmax(patch), patch.shape)
                    dx[n, c, y_start + max_y, x_start + max_x] += dout[n, c, y, x_pos]

    return dx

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
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    HEIGHT = 28
    WIDTH = 28
    CHANNELS = 1

    # split images into validation and training set
    x_val, y_val = x_train[val_idx], y_train[val_idx]
    x_train, y_train = x_train[train_idx], y_train[train_idx]

    # Preprocessing:
    # Step 1: Insert channel dim of 1 for grayscale and normalize so that every pixel value is between [0, 1]
    x_train = (x_train / 255.).reshape(-1, CHANNELS, HEIGHT, WIDTH)
    x_val = (x_val / 255.).reshape(-1, CHANNELS, HEIGHT, WIDTH)
    x_test = (x_test / 255.).reshape(-1, CHANNELS, HEIGHT, WIDTH)

    # Step 2:
    training_labels = one_hot_encoding(y_train, num_labels)
    validation_labels = one_hot_encoding(y_val, num_labels)
    test_labels = one_hot_encoding(y_test, num_labels)

    # Output the size of the convolution
    conv_height = (HEIGHT - kernel_size + 2 * padding) // stride + 1
    pool_height = (conv_height - pool_size) // pool_stride + 1
    flat_size = num_filters * pool_height * pool_height

    # how many input nums are multiplied and summed together to produce a single output value in that layer
    fan_in_conv = CHANNELS * kernel_size * kernel_size
    kernels = rng.normal(0, np.sqrt(2.0 / fan_in_conv), size=(num_filters, CHANNELS, kernel_size, kernel_size))
    weights_fc = rng.normal(0, np.sqrt(2.0 / flat_size), size = (flat_size, num_labels))

    conv_bias = np.zeros(num_filters)
    bias_fc = np.zeros(num_labels)



if __name__ == __main__:
    main()

