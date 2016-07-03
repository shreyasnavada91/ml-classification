#!/usr/bin/env python
"""Example usage of ML classification pipeline."""
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_iris_dataset
from models import Models
from evaluation import evaluate_model, print_evaluation
from validation import ValidationUtils

def main():
    print("="*60)
    print("ML Classification - scikit-learn 0.18 Example")
    print("="*60)
    
    # Load data
    print("\nLoading Iris dataset...")
    df, feature_names, class_names = load_iris_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {feature_names}")
    print(f"Classes: {class_names}")
    
    # Prepare data
    X = df[feature_names].values
    y = df['target'].values
    
    # Split data
    X_train, X_test, y_train, y_test = ValidationUtils.train_validation_split(
        X, y, test_size=0.2, random_state=42, stratified=True
    )
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Train models
    print("\nTraining models...")
    models = Models()
    
    best_model = None
    best_accuracy = 0
    
    for model_name, model in models.get_all_models():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = evaluate_model(y_test, predictions, classes=class_names)
        
        print(f"\n{model_name}:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        
        if metrics['accuracy'] > best_accuracy:
            best_accuracy = metrics['accuracy']
            best_model = model_name
    
    print(f"\n{'='*60}")
    print(f"Best model: {best_model} with accuracy: {best_accuracy:.4f}")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    main()
