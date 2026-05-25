import numpy as np
def backprop( z1, a1, z2, a2, y, probs, X, W1, W2, W3):
    N = probs.shape[0]
    dz3 =(probs - y)/N
    dW3 = a2.T @ dz3
    db3 = np.sum(dz3, axis=0, keepdims=True)
    da2 = dz3 @ W3.T
    dz2 = da2 * relu_derivative(z2)
    dW2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)
    da1 = dz2 @ W2.T
    dz1 = da1 * relu_derivative(z1)
    dW1 = X.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)

    return {
    "W1": dW1, "b1": db1,
    "W2": dW2, "b2": db2,
    "W3": dW3, "b3": db3
}

def relu_derivative(z):
    return (z > 0).astype(float)
