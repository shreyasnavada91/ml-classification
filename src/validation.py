#!/usr/bin/env python
"""Model validation utilities."""
import numpy as np
from sklearn.model_selection import (
    train_test_split, 
    KFold, 
    StratifiedKFold,
    LeaveOneOut,
    ShuffleSplit,
    StratifiedShuffleSplit
)
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

class ValidationUtils:
    """Model validation utilities."""
    
    @staticmethod
    def train_validation_split(X, y, test_size=0.2, random_state=42, stratified=True):
        """Split data into train and validation sets."""
        if stratified:
            return train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
        else:
            return train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
    
    @staticmethod
    def kfold_cv(X, y, n_splits=5, stratified=False, random_state=42):
        """Create K-Fold cross-validation splits."""
        if stratified:
            kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        else:
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        
        splits = []
        for train_idx, val_idx in kf.split(X, y):
            splits.append((train_idx, val_idx))
        
        return splits
    
    @staticmethod
    def plot_learning_curve(train_sizes, train_scores, val_scores, title='Learning Curve'):
        """Plot learning curve."""
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color='blue', label='Training Score')
        plt.plot(train_sizes, np.mean(val_scores, axis=1), 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                         np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1, color='blue')
        plt.fill_between(train_sizes, np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                         np.mean(val_scores, axis=1) + np.std(val_scores, axis=1), alpha=0.1, color='red')
        plt.xlabel('Training Examples')
        plt.ylabel('Score')
        plt.title(title)
        plt.legend(loc='best')
        plt.grid(True)
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, classes, title='Confusion Matrix'):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)
        
        fmt = 'd'
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], fmt),
                        horizontalalignment="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.tight_layout()
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()

def validate_model(model, X, y, cv=5, scoring='accuracy'):
    """Validate model with cross-validation."""
    from sklearn.model_selection import cross_validate
    
    scoring_list = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
    
    if scoring not in scoring_list:
        scoring_list = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
    
    cv_results = cross_validate(
        model, X, y, cv=cv, scoring=scoring_list, return_train_score=True
    )
    
    return {
        'train_accuracy': np.mean(cv_results['train_accuracy']),
        'val_accuracy': np.mean(cv_results['test_accuracy']),
        'train_precision': np.mean(cv_results['train_precision_weighted']),
        'val_precision': np.mean(cv_results['test_precision_weighted']),
        'train_recall': np.mean(cv_results['train_recall_weighted']),
        'val_recall': np.mean(cv_results['test_recall_weighted']),
        'train_f1': np.mean(cv_results['train_f1_weighted']),
        'val_f1': np.mean(cv_results['test_f1_weighted'])
    }
