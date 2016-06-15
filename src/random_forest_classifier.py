"""
Random Forest Classifier - 2016-2022 Version
- scikit-learn 1.0.x
- Feature importance, cross-validation, grid search
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class RandomForestClassifier2022:
    """Random Forest Classifier - 2022 version"""
    
    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
            verbose=0
        )
        self.trained = False
        
    def fit(self, X_train, y_train):
        print(f"Training Random Forest with {self.model.n_estimators} trees...")
        self.model.fit(X_train, y_train)
        self.trained = True
        self.feature_importances_ = dict(zip(X_train.columns, self.model.feature_importances_))
        print(f"Training accuracy: {self.model.score(X_train, y_train):.4f}")
        return self
    
    def predict(self, X_test):
        if not self.trained:
            raise ValueError("Model must be fitted")
        return self.model.predict(X_test)
    
    def evaluate(self, X_test, y_test):
        if not self.trained:
            raise ValueError("Model must be fitted")
        
        predictions = self.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions, output_dict=True)
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print(classification_report(y_test, predictions))
        return {'accuracy': accuracy, 'report': report}
    
    def save_model(self, filepath):
        """Save model using joblib - 2022"""
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model - 2022 style"""
        self.model = joblib.load(filepath)
        self.trained = True
        print(f"Model loaded from {filepath}")
