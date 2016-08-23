import tensorflow as tf
from tensorflow import keras

class NeuralNetwork:
    def __init__(self, input_dim, n_classes):
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.model = keras.Sequential()
    def build_model(self):
        self.model.add(keras.layers.Dense(64, activation='relu'))
        self.model.add(keras.layers.Dense(self.n_classes, activation='softmax'))
