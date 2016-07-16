#!/usr/bin/env python
"""Visualization utilities for ML models."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

class ModelVisualizer:
    """Model visualization utilities."""
    
    def __init__(self, y_true, y_pred, y_proba=None, classes=None):
        self.y_true = y_true
        self.y_pred = y_pred
        self.y_proba = y_proba
        self.classes = classes
        self.n_classes = len(np.unique(y_true)) if classes is None else len(classes)
    
    def plot_confusion_matrix(self, title='Confusion Matrix', save_path=None):
        """Plot confusion matrix."""
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.classes, yticklabels=self.classes)
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, title='ROC Curve', save_path=None):
        """Plot ROC curve."""
        if self.y_proba is None:
            print("No probability estimates available for ROC curve")
            return
        
        if self.n_classes == 2:
            # Binary classification
            fpr, tpr, _ = roc_curve(self.y_true, self.y_proba)
            roc_auc = auc(fpr, tpr)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (area = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(title)
            plt.legend(loc='lower right')
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
        else:
            # Multi-class classification
            from sklearn.preprocessing import label_binarize
            y_true_binarized = label_binarize(self.y_true, classes=range(self.n_classes))
            
            fpr = dict()
            tpr = dict()
            roc_auc = dict()
            
            for i in range(self.n_classes):
                fpr[i], tpr[i], _ = roc_curve(y_true_binarized[:, i], self.y_proba[:, i])
                roc_auc[i] = auc(fpr[i], tpr[i])
            
            # Compute micro-average
            fpr["micro"], tpr["micro"], _ = roc_curve(y_true_binarized.ravel(), self.y_proba.ravel())
            roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr["micro"], tpr["micro"], 
                    label=f'micro-average ROC curve (area = {roc_auc["micro"]:.2f})',
                    color='deeppink', linestyle='--', linewidth=4)
            
            for i in range(self.n_classes):
                plt.plot(fpr[i], tpr[i], 
                        label=f'ROC curve of class {i} (area = {roc_auc[i]:.2f})')
            
            plt.plot([0, 1], [0, 1], 'k--', lw=2)
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(title)
            plt.legend(loc='lower right')
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.show()
    
    def plot_precision_recall_curve(self, title='Precision-Recall Curve', save_path=None):
        """Plot precision-recall curve."""
        if self.y_proba is None:
            print("No probability estimates available for PR curve")
            return
        
        from sklearn.metrics import precision_recall_curve
        
        precision, recall, _ = precision_recall_curve(self.y_true, self.y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, 'b-', linewidth=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(title)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, feature_names=None, title='Feature Importance', save_path=None):
        """Plot feature importance (for tree-based models)."""
        # Placeholder - in practice, this would extract feature importance from model
        print("Feature importance plot requires a model with feature_importances_ attribute")
        print("For tree-based models, use: model.feature_importances_")

def plot_training_history(history, metrics=['loss', 'accuracy'], save_path=None):
    """Plot training history for neural networks."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 4))
    
    for i, metric in enumerate(metrics):
        if metric in history.history:
            axes[i].plot(history.history[metric], label='Training')
            if f'val_{metric}' in history.history:
                axes[i].plot(history.history[f'val_{metric}'], label='Validation')
            axes[i].set_xlabel('Epoch')
            axes[i].set_ylabel(metric.capitalize())
            axes[i].set_title(f'Training {metric.capitalize()}')
            axes[i].legend()
            axes[i].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
