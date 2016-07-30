#!/usr/bin/env python
"""Advanced models with scikit-learn 0.24+ features."""
import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    AdaBoostClassifier, ExtraTreesClassifier, voting,
    HistGradientBoostingClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import warnings
warnings.filterwarnings('ignore')

class AdvancedModels:
    """Advanced ensemble and hybrid models."""
    
    def __init__(self):
        self.models = {}
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all models."""
        self.models = {
            'ransac': self._create_ransac(),
            'xgboost_like': self._create_xgboost_like(),
            'extra_trees': self._create_extra_trees(),
            'hist_gb': self._create_hist_gb(),
            'stacking': self._create_stacking(),
            'voting_hard': self._create_voting('hard'),
            'voting_soft': self._create_voting('soft'),
            'mlp': self._create_mlp(),
            'ridge': self._create_ridge()
        }
    
    def _create_ransac(self):
        """RANSAC classifier."""
        from sklearn.linear_model import RANSACRegressor
        from sklearn.multiclass import OneVsRestClassifier
        
        base = LogisticRegression(max_iter=1000, random_state=42)
        return Pipeline([
            ('scaler', StandardScaler()),
            ('ransac', OneVsRestClassifier(RANSACRegressor(base_estimator=base, max_trials=100)))
        ])
    
    def _create_xgboost_like(self):
        """XGBoost-like gradient boosting."""
        return Pipeline([
            ('scaler', StandardScaler()),
            ('gb', GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42,
                min_samples_split=10,
                min_samples_leaf=5
            ))
        ])
    
    def _create_extra_trees(self):
        """Extra Trees classifier."""
        return Pipeline([
            ('scaler', StandardScaler()),
            ('et', ExtraTreesClassifier(
                n_estimators=200,
                max_depth=None,
                random_state=42,
                n_jobs=-1
            ))
        ])
    
    def _create_hist_gb(self):
        """Histogram-based gradient boosting."""
        return Pipeline([
            ('scaler', StandardScaler()),
            ('hgb', HistGradientBoostingClassifier(
                max_iter=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            ))
        ])
    
    def _create_stacking(self):
        """Stacking classifier."""
        base_models = [
            ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42)),
            ('svm', Pipeline([('scaler', StandardScaler()), ('svc', SVC(probability=True, random_state=42))]))
        ]
        
        return StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(max_iter=1000, random_state=42),
            passthrough=False,
            n_jobs=-1
        )
    
    def _create_voting(self, method='hard'):
        """Voting classifier."""
        estimators = [
            ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42)),
            ('knn', Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=5))]))
        ]
        
        return voting.VotingClassifier(
            estimators=estimators,
            voting=method,
            n_jobs=-1
        )
    
    def _create_mlp(self):
        """MLP classifier."""
        return Pipeline([
            ('scaler', StandardScaler()),
            ('mlp', MLPClassifier(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=42,
                early_stopping=True
            ))
        ])
    
    def _create_ridge(self):
        """Ridge classifier."""
        return Pipeline([
            ('scaler', StandardScaler()),
            ('ridge', RidgeClassifier(alpha=1.0, random_state=42))
        ])
    
    def get_all_models(self):
        """Get all models."""
        return list(self.models.items())
    
    def get_model(self, name):
        """Get a model by name."""
        return self.models.get(name)

def create_feature_pipeline(numeric_features, categorical_features):
    """Create feature preprocessing pipeline."""
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor

def train_and_evaluate(model, X_train, y_train, X_test, y_test, model_name='Model'):
    """Train and evaluate a model."""
    from sklearn.metrics import accuracy_score, classification_report
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    return {
        'accuracy': accuracy,
        'report': report,
        'predictions': y_pred,
        'model': model
    }
