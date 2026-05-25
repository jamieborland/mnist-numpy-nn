from src.data import MnistDataloader
from src.network import forward
from src.data_test import show_images

import numpy as np
import matplotlib.pyplot as plt
from os.path  import join 

# --- Load data ---
input_path = 'data'
training_images_filepath = join(input_path, 'train-images.idx3-ubyte')
training_labels_filepath = join(input_path, 'train-labels.idx1-ubyte')
test_images_filepath = join(input_path, 't10k-images.idx3-ubyte')
test_labels_filepath = join(input_path, 't10k-labels.idx1-ubyte')

mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath,
                                    test_images_filepath, test_labels_filepath)
(_, _), (x_test, y_test) = mnist_dataloader.load_data()

# --- Load weights ---
parameters = dict(np.load('models/weights.npz'))

# --- Forward pass ---
_, _, _, _, _, probs = forward(x_test, parameters['W1'], parameters['b1'],
                                        parameters['W2'], parameters['b2'],
                                        parameters['W3'], parameters['b3'])

# --- Get predicted and true labels ---
predicted = np.argmax(probs, axis=1)
true      = np.argmax(y_test, axis=1)

# --- Split correct and incorrect ---
correct_mask   = predicted == true
incorrect_mask = predicted != true

correct_images   = x_test[correct_mask]
incorrect_images = x_test[incorrect_mask]
correct_titles   = [f'Pred: {p}  True: {t}' for p, t in zip(predicted[correct_mask],   true[correct_mask])]
incorrect_titles = [f'Pred: {p}  True: {t}' for p, t in zip(predicted[incorrect_mask], true[incorrect_mask])]

n = 10
show_images(correct_images[:n],   correct_titles[:n])
show_images(incorrect_images[:n], incorrect_titles[:n])