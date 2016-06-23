#!/usr/bin/env python
"""Feature engineering utilities."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.decomposition import PCA

class FeatureScaler:
    """Feature scaling utilities."""
    
    def __init__(self, method='standard'):
        self.method = method
        self.scaler = None
        self._init_scaler()
    
    def _init_scaler(self):
        if self.method == 'standard':
            self.scaler = StandardScaler()
        elif self.method == 'minmax':
            self.scaler = MinMaxScaler()
        elif self.method == 'normalize':
            self.scaler = Normalizer()
    
    def fit(self, X):
        self.scaler.fit(X)
        return self
    
    def transform(self, X):
        return self.scaler.transform(X)
    
    def fit_transform(self, X):
        return self.scaler.fit_transform(X)

class FeatureSelector:
    """Feature selection utilities."""
    
    def __init__(self, method='chi2', k=10):
        self.method = method
        self.k = k
        self.selector = None
        self._init_selector()
    
    def _init_selector(self):
        if self.method == 'chi2':
            self.selector = SelectKBest(chi2, k=self.k)
        elif self.method == 'mutual_info':
            self.selector = SelectKBest(mutual_info_classif, k=self.k)
    
    def fit(self, X, y):
        self.selector.fit(X, y)
        return self
    
    def transform(self, X):
        return self.selector.transform(X)
    
    def get_support(self, indices=False):
        return self.selector.get_support(indices=indices)

class FeatureReducer:
    """Feature dimensionality reduction."""
    
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
    
    def fit(self, X):
        self.pca.fit(X)
        return self
    
    def transform(self, X):
        return self.pca.transform(X)
    
    def fit_transform(self, X):
        return self.pca.fit_transform(X)
    
    def explained_variance_ratio(self):
        return self.pca.explained_variance_ratio_
