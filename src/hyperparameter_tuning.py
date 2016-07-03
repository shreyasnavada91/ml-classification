#!/usr/bin/env python
"""Hyperparameter tuning utilities."""
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from scipy.stats import randint, uniform
import warnings
warnings.filterwarnings('ignore')

class HyperparameterTuner:
    """Hyperparameter tuning utilities."""
    
    def __init__(self, estimator, param_grid, cv=5, scoring='accuracy', verbose=1):
        self.estimator = estimator
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring
        self.verbose = verbose
        self.grid_search = None
    
    def grid_search_tune(self, X, y):
        """Perform grid search."""
        self.grid_search = GridSearchCV(
            estimator=self.estimator,
            param_grid=self.param_grid,
            cv=self.cv,
            scoring=self.scoring,
            verbose=self.verbose,
            n_jobs=-1
        )
        self.grid_search.fit(X, y)
        return self.grid_search
    
    def random_search_tune(self, X, y, n_iter=10):
        """Perform random search."""
        random_search = RandomizedSearchCV(
            estimator=self.estimator,
            param_distributions=self.param_grid,
            n_iter=n_iter,
            cv=self.cv,
            scoring=self.scoring,
            verbose=self.verbose,
            n_jobs=-1,
            random_state=42
        )
        random_search.fit(X, y)
        return random_search
    
    def get_best_params(self):
        """Get best parameters."""
        if self.grid_search:
            return self.grid_search.best_params_
        return None
    
    def get_best_score(self):
        """Get best score."""
        if self.grid_search:
            return self.grid_search.best_score_
        return None

def tune_logistic_regression(X, y, cv=5):
    """Tune Logistic Regression."""
    from sklearn.linear_model import LogisticRegression
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('logistic', LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    param_grid = {
        'logistic__C': [0.001, 0.01, 0.1, 1, 10, 100],
        'logistic__penalty': ['l1', 'l2'],
        'logistic__solver': ['liblinear', 'saga']
    }
    
    tuner = HyperparameterTuner(pipeline, param_grid, cv=cv)
    tuner.grid_search_tune(X, y)
    
    return {
        'best_params': tuner.get_best_params(),
        'best_score': tuner.get_best_score()
    }

def tune_random_forest(X, y, cv=5):
    """Tune Random Forest."""
    from sklearn.ensemble import RandomForestClassifier
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['auto', 'sqrt', 'log2']
    }
    
    tuner = HyperparameterTuner(
        RandomForestClassifier(random_state=42), 
        param_grid, 
        cv=cv
    )
    tuner.grid_search_tune(X, y)
    
    return {
        'best_params': tuner.get_best_params(),
        'best_score': tuner.get_best_score()
    }

def tune_svm(X, y, cv=5):
    """Tune SVM."""
    from sklearn.svm import SVC
    
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
        'kernel': ['rbf', 'poly', 'sigmoid']
    }
    
    tuner = HyperparameterTuner(SVC(), param_grid, cv=cv)
    tuner.grid_search_tune(X, y)
    
    return {
        'best_params': tuner.get_best_params(),
        'best_score': tuner.get_best_score()
    }
