import numpy as np
def forward(X, W1, b1, W2, b2, W3, b3):
    z1 = X @ W1 + b1
    a1 = np.maximum(0, z1)  # ReLU activation
    z2 = a1 @ W2+ b2
    a2 = np.maximum(0, z2)  # ReLU activation
    z3 = a2@ W3 + b3
    exp_scores = np.exp(z3 - np.max(z3, axis=1, keepdims=True))  # for numerical stability
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    return probs,z1,a1,z2,a2,z3

def he_initialisation(input_size, hidden_size1, hidden_size2, output_size):
    W1 = np.random.randn(input_size, hidden_size1) * np.sqrt(2 / input_size)
    b1 = np.zeros((1, hidden_size1))
    W2 = np.random.randn(hidden_size1, hidden_size2) * np.sqrt(2 / hidden_size1)
    b2 = np.zeros((1, hidden_size2))
    W3 = np.random.randn(hidden_size2, output_size) * np.sqrt(2 / hidden_size2)
    b3 = np.zeros((1, output_size))
    return {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2, 'W3': W3, 'b3': b3}