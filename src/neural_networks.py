#!/usr/bin/env python
"""Neural network models using TensorFlow."""
import tensorflow as tf
from tensorflow import keras
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class NeuralNetwork:
    """Base neural network class."""
    
    def __init__(self, input_dim, n_classes):
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.model = None
    
    def build_model(self):
        raise NotImplementedError
    
    def compile_model(self, optimizer='adam', loss='categorical_crossentropy'):
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['accuracy']
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=32, verbose=1):
        if X_val is not None and y_val is not None:
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                verbose=verbose,
                callbacks=[
                    keras.callbacks.EarlyStopping(monitor='val_loss', patience=10),
                    keras.callbacks.ModelCheckpoint('best_model.h5', save_best_only=True)
                ]
            )
        else:
            history = self.model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                verbose=verbose
            )
        return history
    
    def predict(self, X):
        return self.model.predict(X)
    
    def evaluate(self, X, y):
        results = self.model.evaluate(X, y)
        return dict(zip(self.model.metrics_names, results))

class SimpleMLP(NeuralNetwork):
    """Simple Multi-Layer Perceptron."""
    
    def __init__(self, input_dim, n_classes, hidden_layers=[64, 32], dropout_rate=0.3):
        super().__init__(input_dim, n_classes)
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.build_model()
    
    def build_model(self):
        self.model = keras.Sequential()
        
        # Input layer
        self.model.add(keras.layers.Input(shape=(self.input_dim,)))
        
        # Hidden layers
        for units in self.hidden_layers:
            self.model.add(keras.layers.Dense(units, activation='relu'))
            self.model.add(keras.layers.Dropout(self.dropout_rate))
        
        # Output layer
        if self.n_classes == 2:
            self.model.add(keras.layers.Dense(1, activation='sigmoid'))
        else:
            self.model.add(keras.layers.Dense(self.n_classes, activation='softmax'))
        
        self.compile_model()

class DeepMLP(NeuralNetwork):
    """Deep Multi-Layer Perceptron with batch normalization."""
    
    def __init__(self, input_dim, n_classes, hidden_layers=[128, 64, 32], 
                 dropout_rate=0.4, use_bn=True):
        super().__init__(input_dim, n_classes)
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.use_bn = use_bn
        self.build_model()
    
    def build_model(self):
        self.model = keras.Sequential()
        
        self.model.add(keras.layers.Input(shape=(self.input_dim,)))
        
        for i, units in enumerate(self.hidden_layers):
            self.model.add(keras.layers.Dense(units, activation='relu'))
            if self.use_bn:
                self.model.add(keras.layers.BatchNormalization())
            self.model.add(keras.layers.Dropout(self.dropout_rate))
        
        if self.n_classes == 2:
            self.model.add(keras.layers.Dense(1, activation='sigmoid'))
        else:
            self.model.add(keras.layers.Dense(self.n_classes, activation='softmax'))
        
        self.compile_model()

class CNN1D(NeuralNetwork):
    """1D Convolutional Neural Network."""
    
    def __init__(self, input_dim, n_classes, n_filters=64, kernel_size=3):
        super().__init__(input_dim, n_classes)
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.build_model()
    
    def build_model(self):
        # Reshape for 1D CNN
        seq_length = self.input_dim
        
        self.model = keras.Sequential()
        self.model.add(keras.layers.Input(shape=(seq_length, 1)))
        
        # Convolutional layers
        self.model.add(keras.layers.Conv1D(self.n_filters, self.kernel_size, activation='relu'))
        self.model.add(keras.layers.MaxPooling1D(2))
        self.model.add(keras.layers.Conv1D(self.n_filters * 2, self.kernel_size, activation='relu'))
        self.model.add(keras.layers.MaxPooling1D(2))
        
        # Flatten and dense layers
        self.model.add(keras.layers.Flatten())
        self.model.add(keras.layers.Dense(128, activation='relu'))
        self.model.add(keras.layers.Dropout(0.5))
        
        # Output layer
        if self.n_classes == 2:
            self.model.add(keras.layers.Dense(1, activation='sigmoid'))
        else:
            self.model.add(keras.layers.Dense(self.n_classes, activation='softmax'))
        
        self.compile_model()

def create_dataset(X, y, test_size=0.2, random_state=42):
    """Create train/test split for neural networks."""
    from sklearn.model_selection import train_test_split
    from keras.utils import to_categorical
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Convert labels to_categorical
    if len(np.unique(y)) > 2:
        y_train = to_categorical(y_train, num_classes=len(np.unique(y)))
        y_test = to_categorical(y_test, num_classes=len(np.unique(y)))
    
    return X_train, X_test, y_train, y_test
