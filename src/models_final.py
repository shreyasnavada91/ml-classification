#!/usr/bin/env python
"""Models using scikit-learn 1.0+ API."""
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Filter sklearn deprecation warnings
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.simplefilter('ignore', category=ConvergenceWarning)

from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    AdaBoostClassifier, ExtraTreesClassifier, VotingClassifier,
    HistGradientBoostingClassifier, StackingClassifier,
    BaggingClassifier, IsolationForest
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, ComplementNB
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, SelectFromModel, RFE
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV,
    StratifiedKFold, learning_curve
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import joblib
import os

class MLModel:
    """Base ML model class with 1.0+ API compatibility."""
    
    def __init__(self, name, model, preprocessor=None):
        self.name = name
        self.model = model
        self.preprocessor = preprocessor
        self.trained = False
    
    def fit(self, X, y):
        """Fit the model."""
        if self.preprocessor is not None:
            X = self.preprocessor.fit_transform(X)
        self.model.fit(X, y)
        self.trained = True
        return self
    
    def predict(self, X):
        """Make predictions."""
        if not self.trained:
            raise ValueError("Model not trained yet")
        
        if self.preprocessor is not None:
            X = self.preprocessor.transform(X)
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        if not hasattr(self.model, 'predict_proba'):
            raise AttributeError(f"{self.name} doesn't support predict_proba")
        
        if self.preprocessor is not None:
            X = self.preprocessor.transform(X)
        
        return self.model.predict_proba(X)
    
    def score(self, X, y):
        """Score the model."""
        if not self.trained:
            raise ValueError("Model not trained yet")
        
        if self.preprocessor is not None:
            X = self.preprocessor.transform(X)
        
        return self.model.score(X, y)
    
    def save(self, filepath):
        """Save the model."""
        if not self.trained:
            raise ValueError("Model not trained yet")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        return self
    
    @classmethod
    def load(cls, filepath):
        """Load a saved model."""
        return joblib.load(filepath)

class ModelFactory:
    """Factory for creating ML models with 1.0+ API."""
    
    @staticmethod
    def create_model(name, **params):
        """Create a model by name."""
        models = {
            # Ensemble methods
            'random_forest': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('rf', RandomForestClassifier(
                    n_estimators=params.get('n_estimators', 100),
                    max_depth=params.get('max_depth', None),
                    min_samples_split=params.get('min_samples_split', 2),
                    min_samples_leaf=params.get('min_samples_leaf', 1),
                    random_state=params.get('random_state', 42),
                    n_jobs=-1,
                    class_weight='balanced'
                ))
            ]),
            
            'gradient_boosting': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('gb', GradientBoostingClassifier(
                    n_estimators=params.get('n_estimators', 100),
                    learning_rate=params.get('learning_rate', 0.1),
                    max_depth=params.get('max_depth', 3),
                    random_state=params.get('random_state', 42)
                ))
            ]),
            
            'hist_gradient_boosting': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('hgb', HistGradientBoostingClassifier(
                    max_iter=params.get('max_iter', 100),
                    learning_rate=params.get('learning_rate', 0.1),
                    max_depth=params.get('max_depth', 6),
                    random_state=params.get('random_state', 42)
                ))
            ]),
            
            'extra_trees': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('et', ExtraTreesClassifier(
                    n_estimators=params.get('n_estimators', 100),
                    max_depth=params.get('max_depth', None),
                    random_state=params.get('random_state', 42),
                    n_jobs=-1
                ))
            ]),
            
            'ada_boost': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('ada', AdaBoostClassifier(
                    n_estimators=params.get('n_estimators', 50),
                    learning_rate=params.get('learning_rate', 1.0),
                    random_state=params.get('random_state', 42)
                ))
            ]),
            
            'voting': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('voting', VotingClassifier(
                    estimators=[
                        ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
                        ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42)),
                        ('knn', KNeighborsClassifier(n_neighbors=5))
                    ],
                    voting=params.get('voting', 'soft')
                ))
            ]),
            
            # Linear models
            'logistic_regression': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('lr', LogisticRegression(
                    max_iter=params.get('max_iter', 1000),
                    C=params.get('C', 1.0),
                    solver=params.get('solver', 'lbfgs'),
                    random_state=params.get('random_state', 42),
                    class_weight='balanced'
                ))
            ]),
            
            'ridge': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('ridge', RidgeClassifier(
                    alpha=params.get('alpha', 1.0),
                    random_state=params.get('random_state', 42)
                ))
            ]),
            
            # Tree-based
            'decision_tree': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('dt', DecisionTreeClassifier(
                    max_depth=params.get('max_depth', None),
                    min_samples_split=params.get('min_samples_split', 2),
                    random_state=params.get('random_state', 42)
                ))
            ]),
            
            'extra_tree': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('et', ExtraTreeClassifier(
                    max_depth=params.get('max_depth', None),
                    random_state=params.get('random_state', 42)
                ))
            ]),
            
            # Neighbors
            'knn': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('knn', KNeighborsClassifier(
                    n_neighbors=params.get('n_neighbors', 5),
                    weights=params.get('weights', 'uniform')
                ))
            ]),
            
            # Naive Bayes
            'gaussian_nb': lambda: GaussianNB(),
            'multinomial_nb': lambda: Pipeline([
                ('scaler', MinMaxScaler()),
                ('mnb', MultinomialNB())
            ]),
            
            # SVM
            'svm': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('svm', SVC(
                    C=params.get('C', 1.0),
                    kernel=params.get('kernel', 'rbf'),
                    gamma=params.get('gamma', 'scale'),
                    probability=params.get('probability', False),
                    random_state=params.get('random_state', 42)
                ))
            ]),
            
            # Neural networks
            'mlp': lambda: Pipeline([
                ('scaler', StandardScaler()),
                ('mlp', MLPClassifier(
                    hidden_layer_sizes=params.get('hidden_layers', (100,)),
                    max_iter=params.get('max_iter', 500),
                    alpha=params.get('alpha', 0.0001),
                    random_state=params.get('random_state', 42),
                    early_stopping=True
                ))
            ])
        }
        
        if name not in models:
            raise ValueError(f"Model '{name}' not found. Available: {list(models.keys())}")
        
        return MLModel(name, models[name]())
    
    @staticmethod
    def create_stacking(models=None, final_estimator=None):
        """Create a stacking classifier."""
        if models is None:
            models = [
                ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
                ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42)),
                ('knn', KNeighborsClassifier(n_neighbors=5))
            ]
        
        if final_estimator is None:
            final_estimator = LogisticRegression(max_iter=1000, random_state=42)
        
        return StackingClassifier(
            estimators=models,
            final_estimator=final_estimator,
            passthrough=False,
            n_jobs=-1
        )

class ModelEnsembler:
    """Ensemble model combining multiple approaches."""
    
    def __init__(self):
        self.models = {}
    
    def add_model(self, name, model):
        """Add a model to the ensemble."""
        self.models[name] = model
    
    def fit(self, X, y):
        """Fit all models."""
        for name, model in self.models.items():
            model.fit(X, y)
    
    def predict(self, X, method='vote'):
        """Predict using ensemble method."""
        if method == 'vote':
            return self._majority_vote(X)
        elif method == 'average':
            return self._average_proba(X)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _majority_vote(self, X):
        """Majority voting."""
        predictions = []
        for name, model in self.models.items():
            predictions.append(model.predict(X))
        
        predictions = np.array(predictions).T
        from scipy.stats import mode
        final_predictions, _ = mode(predictions, axis=0)
        return final_predictions.flatten()
    
    def _average_proba(self, X):
        """Average probability."""
        probas = []
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                probas.append(model.predict_proba(X))
        
        return np.mean(probas, axis=0)

def cross_validate_model(model, X, y, cv=5, scoring='accuracy'):
    """Cross-validate a model."""
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return {
        'scores': scores,
        'mean': scores.mean(),
        'std': scores.std(),
        'min': scores.min(),
        'max': scores.max()
    }

def get_learning_curve(model, X, y, cv=5, train_sizes=None):
    """Get learning curve data."""
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 10)
    
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=train_sizes, n_jobs=-1, scoring='accuracy'
    )
    
    return {
        'train_sizes': train_sizes,
        'train_scores': train_scores,
        'val_scores': val_scores,
        'train_mean': train_scores.mean(axis=1),
        'val_mean': val_scores.mean(axis=1),
        'train_std': train_scores.std(axis=1),
        'val_std': val_scores.std(axis=1)
    }
