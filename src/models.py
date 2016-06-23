#!/usr/bin/env python
"""Machine learning models for classification."""
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
import numpy as np

class Models:
    """Collection of classification models."""
    
    def __init__(self):
        self.models = {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'knn': KNeighborsClassifier(n_neighbors=3),
            'decision_tree': DecisionTreeClassifier(random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'svm': SVC(kernel='rbf', random_state=42),
            'naive_bayes': GaussianNB()
        }
    
    def get_model(self, name):
        """Get a model by name."""
        return self.models.get(name)
    
    def get_all_models(self):
        """Get all models."""
        return list(self.models.items())
    
    def train_model(self, model, X_train, y_train):
        """Train a model."""
        model.fit(X_train, y_train)
        return model
    
    def predict(self, model, X_test):
        """Make predictions."""
        return model.predict(X_test)
    
    def evaluate(self, model, X_test, y_test):
        """Evaluate model performance."""
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        
        y_pred = self.predict(model, X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'report': report,
            'confusion_matrix': conf_matrix
        }

class ModelEnsemble:
    """Ensemble model combining multiple classifiers."""
    
    def __init__(self, models):
        self.models = models
    
    def fit(self, X, y):
        """Fit all models."""
        for name, model in self.models:
            model.fit(X, y)
    
    def predict(self, X):
        """Predict using majority voting."""
        predictions = []
        for name, model in self.models:
            predictions.append(model.predict(X))
        
        # Majority voting
        predictions = np.array(predictions)
        final_predictions = []
        for i in range(len(X)):
            votes = predictions[:, i]
            final_predictions.append(max(set(votes), key=list(votes).count))
        
        return np.array(final_predictions)
    
    def evaluate(self, X, y):
        """Evaluate ensemble."""
        y_pred = self.predict(X)
        from sklearn.metrics import accuracy_score
        return accuracy_score(y, y_pred)
