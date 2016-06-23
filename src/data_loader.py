#!/usr/bin/env python
"""Data loading utilities for ML classification project."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, load_breast_cancer

def load_iris_dataset():
    """Load the Iris dataset."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    df['target_name'] = df['target'].map(dict(enumerate(iris.target_names)))
    return df, iris.feature_names, iris.target_names

def load_wine_dataset():
    """Load the Wine dataset."""
    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df['target'] = wine.target
    df['target_name'] = df['target'].map(dict(enumerate(wine.target_names)))
    return df, wine.feature_names, wine.target_names

def load_breast_cancer_dataset():
    """Load the Breast Cancer dataset."""
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    df['target_name'] = df['target'].map(dict(enumerate(cancer.target_names)))
    return df, cancer.feature_names, cancer.target_names

def load_custom_dataset(filepath):
    """Load a custom CSV dataset."""
    df = pd.read_csv(filepath)
    return df

def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into training and test sets."""
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
