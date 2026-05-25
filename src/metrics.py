import numpy as np
def accuracy(probs, y):
    predicted_classes = np.argmax(probs, axis=1)
    true_classes = np.argmax(y, axis=1)
    acc = np.mean(predicted_classes == true_classes)
    return acc

