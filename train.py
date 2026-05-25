from src.data import MnistDataloader
from src.network import forward, he_initialisation
from src.loss import cross_entropy_loss
from src.optimiser import SGD
from src.metrics import accuracy
from src.backprop import backprop
from os.path  import join         
import numpy as np


hidden_size_1 = 128
hidden_size_2 = 64
learning_rate = 0.01
batch_size = 32
max_epochs = 20

input_path = 'data'
training_images_filepath = join(input_path, 'train-images.idx3-ubyte')
training_labels_filepath = join(input_path, 'train-labels.idx1-ubyte')
test_images_filepath = join(input_path, 't10k-images.idx3-ubyte')
test_labels_filepath = join(input_path, 't10k-labels.idx1-ubyte')

mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
(x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()

def train(x_train, y_train, x_test, y_test, hidden_size_1, hidden_size_2, learning_rate, batch_size, max_epochs):
    input_size = x_train.shape[1]
    output_size = y_train.shape[1]
    parameters = he_initialisation(input_size, hidden_size_1, hidden_size_2, output_size)
    for epoch in range(max_epochs):
        indices= np.random.permutation(x_train.shape[0])
        x_train_shuffled = x_train[indices]
        y_train_shuffled = y_train[indices]
        for i in range(0, x_train.shape[0], batch_size):
            x = x_train_shuffled[i:i+batch_size]
            y = y_train_shuffled[i:i+batch_size]
            probs, z1, a1, z2, a2, z3 = forward(x, parameters['W1'], parameters['b1'], parameters['W2'], parameters['b2'], parameters['W3'], parameters['b3'])
            loss = cross_entropy_loss(probs,y)
            gradients = backprop(z1, a1, z2, a2, y, probs, x, parameters['W1'], parameters['W2'], parameters['W3'])
            parameters = SGD(parameters, gradients, learning_rate)
        train_probs, _, _, _, _, _ = forward(x_train, parameters['W1'], parameters['b1'],
                                      parameters['W2'], parameters['b2'],
                                      parameters['W3'], parameters['b3'])
        train_acc = accuracy(train_probs, y_train)
        train_loss = cross_entropy_loss(train_probs, y_train)
        test_probs, _, _, _, _, _ = forward(x_test, parameters['W1'], parameters['b1'], parameters['W2'], parameters['b2'], parameters['W3'], parameters['b3'])
        test_acc = accuracy(test_probs, y_test)
        print(f'Epoch {epoch+1}/{max_epochs}, Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}, Test Accuracy: {test_acc:.4f}')

    return parameters
    

parameters = train(x_train, y_train, x_test, y_test, hidden_size_1, hidden_size_2, learning_rate, batch_size, max_epochs)
np.savez('models/weights.npz', **parameters)

