# ML Classification - 2016-2022

## Overview
Machine learning classification system with Random Forest and categorization models.

## Technologies (2016-2022)
- **Python**: 3.6 → 3.9
- **ML Libraries**: scikit-learn 0.24 → 1.0, pandas 1.2 → 1.4
- **Frameworks**: TensorFlow 2.x (later), spaCy (2022)
- **Tools**: Jupyter Notebooks, pytest, Docker

## Models Implemented
1. **Random Forest Classifier** - Categorical classification
2. **Text categorization** - NLP classification
3. **Customer segmentation** - Unsupervised learning
4. **Churn prediction** - Logistic regression

## Key Features
- Feature importance analysis
- Cross-validation
- Grid search hyperparameter tuning
- Model persistence (joblib pickle)
- Evaluation metrics (accuracy, precision, recall, F1)

## Bug Fixes Applied
1. **Data leakage prevention** - Proper train/test split
2. **Feature scaling** - StandardScaler before training
3. **Class imbalance** - Stratified splits for imbalanced data
4. **Memory optimization** - Efficient data loading with chunking

## Usage (2022 Style)
```python
from ml_classification import DataPreprocessor, RandomForestClassifier

preprocessor = DataPreprocessor()
df = preprocessor.load_data('data.csv')
preprocessor.handle_missing_values()

clf = RandomForestClassifier(n_estimators=100, max_depth=10)
clf.fit(X_train, y_train)
clf.evaluate(X_test, y_test)
clf.save_model('model.joblib')
```
