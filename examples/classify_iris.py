#!/usr/bin/env python
"""Classify Iris dataset using modern scikit-learn."""
import numpy as np
import pandas as pd
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from models_final import ModelFactory, MLModel

def main():
    print("="*70)
    print("ML Classification - scikit-learn 1.0+ Example")
    print("="*70)
    
    # Load data
    print("\n1. Loading Iris dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target
    
    print(f"   Dataset shape: {X.shape}")
    print(f"   Features: {list(iris.feature_names)}")
    print(f"   Classes: {list(iris.target_names)}")
    print(f"   Class distribution: {np.bincount(y)}")
    
    # Split data
    print("\n2. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Training: {len(X_train)}, Testing: {len(X_test)}")
    
    # Create models
    print("\n3. Training models...")
    factory = ModelFactory()
    
    model_names = [
        'random_forest',
        'gradient_boosting',
        'hist_gradient_boosting',
        'extra_trees',
        'logistic_regression',
        'knn',
        'svm',
        'mlp'
    ]
    
    results = {}
    best_model = None
    best_accuracy = 0
    
    for name in model_names:
        try:
            model = factory.create_model(name)
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            results[name] = {'accuracy': accuracy, 'model': model}
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model = name
            
            print(f"   {name}: {accuracy:.4f}")
            
        except Exception as e:
            print(f"   {name}: FAILED - {e}")
    
    # Print results
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    for name, result in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
        print(f"{name:30s} Accuracy: {result['accuracy']:.4f}")
    
    print(f"\nBest model: {best_model} ({best_accuracy:.4f})")
    print("="*70)
    
    # Detailed evaluation of best model
    print(f"\n4. Detailed evaluation of {best_model}:")
    best_result = results[best_model]
    y_pred = best_result['model'].predict(X_test)
    
    print(f"Accuracy: {best_result['accuracy']:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Save best model
    print(f"\n5. Saving best model...")
    best_result['model'].save(f'models/{best_model}_iris.joblib')
    print(f"   Model saved to: models/{best_model}_iris.joblib")
    
    print("\n" + "="*70)
    print("Classification completed successfully!")
    print("="*70)

if __name__ == '__main__':
    main()
