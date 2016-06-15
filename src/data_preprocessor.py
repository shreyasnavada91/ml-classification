"""
Data Preprocessor - 2016-2022 Version
- Pandas 1.4.x, scikit-learn 1.0.x
- Feature scaling, missing value handling
- Train/test split with stratification
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import json
import pickle

class DataPreprocessor:
    """Data preprocessor for ML pipeline (2022 version)"""
    
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='mean')
        self.feature_columns = None
        self.target_column = None
        
    def load_data(self, filepath):
        """Load data from CSV"""
        print(f"Loading data from {filepath}...")
        self.data = pd.read_csv(filepath)
        return self.data
    
    def infer_data_types(self):
        """Identify numeric and categorical columns"""
        self.numeric_columns = self.data.select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.categorical_columns = self.data.select_dtypes(include=['object', 'category']).columns.tolist()
        return self.numeric_columns, self.categorical_columns
    
    def handle_missing_values(self):
        """Handle missing values - 2022 approach"""
        if self.numeric_columns:
            self.data[self.numeric_columns] = self.imputer.fit_transform(self.data[self.numeric_columns])
        
        for col in self.categorical_columns:
            if self.data[col].isnull().any():
                mode_val = self.data[col].mode()[0]
                self.data[col] = self.data[col].fillna(mode_val)
        
        return self.data
    
    def encode_categorical(self):
        """Encode categorical variables"""
        for col in self.categorical_columns:
            le = LabelEncoder()
            self.data[col] = le.fit_transform(self.data[col].astype(str))
            self.label_encoders[col] = le
        return self.data
    
    def split_data(self, target_column, feature_columns=None):
        """Split data - 2022 version with stratification"""
        self.target_column = target_column
        
        if feature_columns is None:
            feature_columns = self.numeric_columns.copy()
            if target_column in feature_columns:
                feature_columns.remove(target_column)
        
        X = self.data[feature_columns]
        y = self.data[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=y if len(y.unique()) < 10 else None
        )
        
        return X_train, X_test, y_train, y_test
    
    def save_preprocessor(self, filepath):
        """Save preprocessor - 2022 style using pickle"""
        data = {
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'imputer': self.imputer
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
