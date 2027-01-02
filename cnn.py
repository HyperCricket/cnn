import numpy as np

BATCH_AX, CH_AX, OUT_H_AX, OUT_W_AX, KH_AX, KW_AX = 0, 1, 2, 3, 4, 5


def load_data(path):
    with np.load(path) as f:
        x_train, y_train = f["x_train"], f["y_train"]
        x_test, y_test = f["x_test"], f["y_test"]
        return (x_train, y_train), (x_test, y_test)


def one_hot_encoding(labels, dimensions=10):
    one_hot_labels = labels[..., None] == np.arange(dimensions)[None]

    return one_hot_labels.astype(np.float64)


def relu(x):
    return np.maximum(0, x)


def relu2deriv(x):
    return (x > 0).astype(x.dtype)


def softmax(z):
    # Numerically stable implementation of softmax

    """Subtract np.max to ensure that all numbers are between [0, 1] without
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

    N, _C, H, W = x.shape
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

    windows = np.lib.stride_tricks.sliding_window_view(x_pad, (KH, KW), axis=(2, 3))
    windows = windows[:, :, ::stride, ::stride, :, :]

    BATCH_AX, CH_AX, OUT_H_AX, OUT_W_AX, KH_AX, KW_AX = 0, 1, 2, 3, 4, 5
    PATCH_ORDER = (BATCH_AX, OUT_H_AX, OUT_W_AX, CH_AX, KH_AX, KW_AX)

    cols = windows.transpose(PATCH_ORDER).reshape(N * out_h * out_w, -1)
    w_col = kernels.reshape(F, -1)

    # Single matmul for the entire batch
    out = cols @ w_col.T + bias
    out = out.reshape(N, out_h, out_w, F).transpose(BATCH_AX, OUT_W_AX, CH_AX, OUT_H_AX)

    cache = (x.shape, kernels, stride, padding, cols, x_pad.shape)
    return out, cache


def conv_backward(dout, cache):
    """Reverses conv_forward using the chain rule. Given the upstream gradient dout, and the cache saved during the forward pass, it computes 3 gradients:
    - dbias: How much the loss changes with respect to each filter's bias
    - dkernels: How much the loss changes with respect to each kernel weights_fc
    - dx: How much the loss changes with respect to the input image/feature map

    dout: (N, F, out_h, out_w)
    cache: (x, kernels, bias, stride, padding)
    """
    x_shape, kernels, stride, padding, cols, x_pad_shape = cache
    N, C, H, W = x_shape
    F, _, KH, KW = kernels.shape
    _, _, out_h, out_w = dout.shape

    dout_col = dout.transpose(BATCH_AX, OUT_H_AX, OUT_W_AX, CH_AX).reshape(
        N * out_h * out_w, F
    )
    w_col = kernels.reshape(F, -1)

    dbias = np.sum(dout, axis=(BATCH_AX, OUT_H_AX, OUT_W_AX))
    dkernels = (dout_col.T @ cols).reshape(F, C, KH, KW)

    dcols = dout_col @ w_col
    dwindows = dcols.reshape(N, out_h, out_w, C, KH, KW).transpose(
        BATCH_AX, OUT_W_AX, CH_AX, OUT_H_AX, KH_AX, KW_AX
    )

    dx_pad = np.zeros(x_pad_shape, dtype=dout.dtype)
    for ky in range(KH):
        y_end = ky + out_h * stride
        for kx in range(KW):
            x_end = kx + out_w * stride
            dx_pad[:, :, ky:y_end, kx:x_end:stride] += dwindows[:, :, :, :, ky, kx]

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
    out_h = H // pool_size
    out_w = W // pool_size

    x_reshaped = x.reshape(N, C, out_h, pool_size, out_w, pool_size)
    out = x_reshaped.max(axis = (3, 5))

    cache = (x_reshaped, out, x.shape, pool_size)
    return out, cache


def maxpool_backward(dout, cache):
    """During backprop, the gradient for a window flows only to the pixel that won the max in the forward pass; every other pixel in that window gets 0.

    dout: (N, C, out_h, out_w)
    cache: (x, pool_size, pool_stride) (from maxpool_forward)
    """
    x_reshaped, out, x_shape, pool_size = cache

    # Mask of positions that match window size
    mask = x_reshaped == out[:, :, :, None, :, None]
    mask_sum = np.sum(mask, axis=(3, 5), keepdims=True)
    dx_reshaped = (mask / mask_sum) * dout[:, :, :, None, :, None]

    return dx_reshaped.reshape(x_shape)


def main():
    seed = 42
    rng = np.random.default_rng(seed)
    (x_train, y_train), (x_test, y_test) = load_data("mnist.npz")
    indices = rng.permutation(len(x_train))

    # Hyperparameters
    lr = 0.005
    epochs = 20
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
    batch_size = 64

    # split images into validation and training set
    x_val, y_val = x_train[val_idx], y_train[val_idx]
    # x_val, y_val = x_train[:100], y_train[:100]
    x_train, y_train = x_train[train_idx], y_train[train_idx]
    # x_train, y_train = x_train[:500], y_train[:500]

    # Preprocessing:
    # Step 1: Insert channel dim of 1 for grayscale and normalize so that every pixel value is between [0, 1]
    x_train = (x_train / 255.0).reshape(-1, CHANNELS, HEIGHT, WIDTH)
    x_val = (x_val / 255.0).reshape(-1, CHANNELS, HEIGHT, WIDTH)
    x_test = (x_test / 255.0).reshape(-1, CHANNELS, HEIGHT, WIDTH)

    # Step 2: one_hot_encoding
    training_labels = one_hot_encoding(y_train)
    val_labels = one_hot_encoding(y_val)
    test_labels = one_hot_encoding(y_test)

    # Output the size of the convolution
    conv_height = (HEIGHT - kernel_size + 2 * padding) // stride + 1
    pool_height = (conv_height - pool_size) // pool_stride + 1
    flat_size = num_filters * pool_height * pool_height

    # how many input nums are multiplied and summed together to produce a single output value in that layer
    fan_in_conv = CHANNELS * kernel_size * kernel_size
    kernels = rng.normal(
        0,
        np.sqrt(2.0 / fan_in_conv),
        size=(num_filters, CHANNELS, kernel_size, kernel_size),
    )
    weights_fc = rng.normal(0, np.sqrt(2.0 / flat_size), size=(flat_size, num_labels))

    conv_bias = np.zeros(num_filters)
    bias_fc = np.zeros(num_labels)

    store_training_loss = []
    store_training_acc = []
    store_val_loss = []
    store_val_acc = []

    num_train = x_train.shape[0]

    for epoch in range(epochs):
        # Shuffle training data at the start of every epoch
        perm = rng.permutation(num_train)
        x_shuffled = x_train[perm]
        y_shuffled = training_labels[perm]

        epoch_loss = 0.0
        epoch_correct = 0

        for start in range(0, num_train, batch_size):
            end = start + batch_size
            x_batch = x_shuffled[start:end]
            y_batch = y_shuffled[start:end]
            n = x_batch.shape[0]

            # Forward pass: Convolution, ReLU, MaxPool, Flatten, Dense, Softmax
            conv_out, conv_cache = conv_forward(
                x_batch, kernels, conv_bias, stride, padding
            )
            relu_out = relu(conv_out)
            pool_out, pool_cache = maxpool_forward(relu_out, pool_size, pool_stride)
            flat = pool_out.reshape(n, -1)
            logits = flat @ weights_fc + bias_fc
            probs = softmax(logits)

            # Cross-entropy loss & Accuracy (cumulation over epoch)
            batch_loss = -np.sum(y_batch * np.log(probs + epsilon))
            epoch_loss += batch_loss
            epoch_correct += np.sum(
                np.argmax(probs, axis=1) == np.argmax(y_batch, axis=1)
            )

            # Backward pass (in reverse order of forward)
            dlogits = (probs - y_batch) / n
            dweights_fc = flat.T @ dlogits
            dbias_fc = np.sum(dlogits, axis=0)

            dflat = dlogits @ weights_fc.T
            dpool = dflat.reshape(pool_out.shape)
            drelu = maxpool_backward(dpool, pool_cache)
            dconv = drelu * relu2deriv(conv_out)
            _, dkernels, dconv_bias = conv_backward(dconv, conv_cache)

            # Gradient descent updates
            kernels -= lr * dkernels
            conv_bias -= lr * dconv_bias
            weights_fc -= lr * dweights_fc
            bias_fc -= lr * dbias_fc

        train_loss = epoch_loss / num_train
        train_acc = epoch_correct / num_train
        store_training_loss.append(train_loss)
        store_training_acc.append(train_acc)

        # Validation with forward only
        val_loss_sum = 0.0
        val_correct = 0
        num_val = x_val.shape[0]

        for start in range(0, num_val, batch_size):
            end = start + batch_size
            x_val_batch = x_val[start:end]
            y_val_batch = val_labels[start:end]
            n = x_val_batch.shape[0]

            v_conv, _ = conv_forward(x_val_batch, kernels, conv_bias, stride, padding)
            v_relu = relu(v_conv)
            v_pool, _ = maxpool_forward(v_relu, pool_size, pool_stride)
            v_flat = v_pool.reshape(n, -1)
            v_probs = softmax(v_flat @ weights_fc + bias_fc)

            val_loss_sum += -np.sum(y_val_batch * np.log(v_probs + epsilon))
            val_correct += np.sum(
                np.argmax(v_probs, axis=1) == np.argmax(y_val_batch, axis=1)
            )

        val_loss = val_loss_sum / num_val
        val_acc = val_correct / num_val
        store_val_loss.append(val_loss)
        store_val_acc.append(val_acc)

        print(
            f"Epoch {epoch + 1}/{epochs}\n",
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}\n"
            f"Validation Loss: {val_loss:.4f}, Acc: {val_acc:.4f}\n",
        )

    test_loss_sum = 0.0
    test_correct = 0
    num_test = x_test.shape[0]

    for start in range(0, num_test, batch_size):
        end = start + batch_size
        x_test_batch = x_test[start:end]
        y_test_batch = test_labels[start:end]
        n = x_test_batch.shape[0]

        test_conv, _ = conv_forward(x_test_batch, kernels, conv_bias, stride, padding)
        test_relu = relu(test_conv)
        test_pool, _ = maxpool_forward(test_relu, pool_size, pool_stride)
        test_flat = test_pool.reshape(n, -1)
        test_probs = softmax(test_flat @ weights_fc + bias_fc)

        test_loss_sum += -np.sum(y_test_batch * np.log(test_probs + epsilon))
        test_correct += np.sum(np.argmax(test_probs, axis=1) == np.argmax(y_test_batch, axis = 1))

    test_loss = test_loss_sum / num_test
    test_acc = test_correct / num_test

    print(f"Final Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

if __name__ == "__main__":
    main()
