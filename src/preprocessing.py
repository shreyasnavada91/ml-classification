#!/usr/bin/env python
"""Data preprocessing utilities for scikit-learn 0.24+."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler,
    Normalizer, Binarizer, OneHotEncoder, LabelEncoder, OrdinalEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.exceptions import NotFittedError
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """Comprehensive data preprocessing pipeline."""
    
    def __init__(self, numeric_transformers='standard', categorical_transformers='onehot'):
        self.numeric_transformers = numeric_transformers
        self.categorical_transformers = categorical_transformers
        self.preprocessor = None
        self.feature_names_ = None
        self.fitted = False
        self._init_preprocessor()
    
    def _init_preprocessor(self):
        """Initialize preprocessing transformers."""
        numeric_transformer_list = []
        categorical_transformer_list = []
        
        # Numeric transformers
        if self.numeric_transformers == 'standard':
            numeric_transformer_list.append(('scaler', StandardScaler()))
        elif self.numeric_transformers == 'minmax':
            numeric_transformer_list.append(('scaler', MinMaxScaler()))
        elif self.numeric_transformers == 'robust':
            numeric_transformer_list.append(('scaler', RobustScaler()))
        elif self.numeric_transformers == 'maxabs':
            numeric_transformer_list.append(('scaler', MaxAbsScaler()))
        elif self.numeric_transformers == 'normalize':
            numeric_transformer_list.append(('scaler', Normalizer()))
        
        numeric_transformer_list.append(('imputer', SimpleImputer(strategy='median')))
        
        # Categorical transformers
        if self.categorical_transformers == 'onehot':
            categorical_transformer_list.append(('encoder', OneHotEncoder(handle_unknown='ignore')))
        elif self.categorical_transformers == 'ordinal':
            categorical_transformer_list.append(('encoder', OrdinalEncoder()))
        
        # Create ColumnTransformer
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', Pipeline(numeric_transformer_list), self._numeric_columns),
                ('cat', Pipeline(categorical_transformer_list), self._categorical_columns)
            ],
            remainder='drop'
        )
    
    def fit(self, X, y=None):
        """Fit the preprocessor."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = X.columns.tolist()
            numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        else:
            n_features = X.shape[1]
            self.feature_names_ = [f'feature_{i}' for i in range(n_features)]
            numeric_cols = list(range(n_features))
            categorical_cols = []
        
        self.preprocessor.fit(X)
        self.fitted = True
        
        return self
    
    def transform(self, X):
        """Transform the data."""
        if not self.fitted:
            raise NotFittedError("Preprocessor not fitted. Call fit() first.")
        return self.preprocessor.transform(X)
    
    def fit_transform(self, X, y=None):
        """Fit and transform the data."""
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X):
        """Inverse transform the data."""
        if not self.fitted:
            raise NotFittedError("Preprocessor not fitted.")
        return self.preprocessor.inverse_transform(X)

def preprocess_for_training(X_train, X_test, y_train, y_test, 
                           numeric_transformers='standard', categorical_transformers='onehot'):
    """Preprocess data for training."""
    preprocessor = DataPreprocessor(
        numeric_transformers=numeric_transformers,
        categorical_transformers=categorical_transformers
    )
    
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    return X_train_processed, X_test_processed, preprocessor

class FeatureEngineer:
    """Feature engineering utilities."""
    
    @staticmethod
    def create_polynomial_features(X, degree=2, interaction_only=False):
        """Create polynomial features."""
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False)
        return poly.fit_transform(X), poly.get_feature_names_out()
    
    @staticmethod
    def get_feature_importance(model, feature_names):
        """Get feature importance."""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_)
        else:
            return None
        
        indices = np.argsort(importances)[::-1]
        top_features = [feature_names[i] for i in indices[:10]]
        top_importances = importances[indices[:10]]
        
        return top_features, top_importances
    
    @staticmethod
    def plot_feature_importance(model, feature_names, title='Feature Importance'):
        """Plot feature importance."""
        top_features, top_importances = FeatureEngineer.get_feature_importance(model, feature_names)
        
        if top_features is None:
            print("Model doesn't support feature importance extraction")
            return
        
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(top_features)), top_importances, align='center')
        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel('Importance')
        plt.title(title)
        plt.gca().invert_yaxis()
        plt.show()

def handle_missing_values(X, strategy='median'):
    """Handle missing values in data."""
    imputer = SimpleImputer(strategy=strategy)
    X_imputed = imputer.fit_transform(X)
    return X_imputed, imputer

def encode_categorical(y):
    """Encode categorical labels."""
    le = LabelEncoder()
    return le.fit_transform(y), le
