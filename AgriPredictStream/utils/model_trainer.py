import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import pickle

class ModelTrainer:
    """Machine learning model training utilities"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.target_name = None
        self.training_history = []
    
    def train_random_forest(self, X, y, **kwargs):
        """
        Train a Random Forest Regressor
        
        Args:
            X: Feature matrix
            y: Target vector
            **kwargs: Random Forest parameters
        
        Returns:
            trained model
        """
        # Default parameters
        default_params = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'random_state': 42,
            'n_jobs': -1
        }
        
        # Update with provided parameters
        params = {**default_params, **kwargs}
        
        # Train model
        self.model = RandomForestRegressor(**params)
        self.model.fit(X, y)
        
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: Test targets
        
        Returns:
            dict: Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        y_pred = self.model.predict(X_test)
        
        metrics = {
            'r2_score': r2_score(y_test, y_pred),
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'mape': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        }
        
        return metrics, y_pred
    
    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation
        
        Args:
            X: Feature matrix
            y: Target vector
            cv: Number of folds
        
        Returns:
            dict: Cross-validation scores
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='r2')
        
        cv_results = {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores
        }
        
        return cv_results
    
    def hyperparameter_tuning(self, X, y, param_grid=None, cv=3):
        """
        Perform hyperparameter tuning using GridSearch
        
        Args:
            X: Feature matrix
            y: Target vector
            param_grid: Parameters to tune
            cv: Cross-validation folds
        
        Returns:
            Best model and parameters
        """
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15],
                'min_samples_split': [2, 5, 10]
            }
        
        rf = RandomForestRegressor(random_state=42, n_jobs=-1)
        
        grid_search = GridSearchCV(
            rf, param_grid, cv=cv, scoring='r2', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X, y)
        
        self.model = grid_search.best_estimator_
        
        return {
            'best_model': grid_search.best_estimator_,
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def get_feature_importance(self, feature_names=None):
        """
        Get feature importance from trained model
        
        Args:
            feature_names: List of feature names
        
        Returns:
            pandas DataFrame with feature importance
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(self.model.feature_importances_))]
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def predict(self, X):
        """
        Make predictions using trained model
        
        Args:
            X: Feature matrix
        
        Returns:
            numpy array: Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        return self.model.predict(X)
    
    def save_model(self, filepath):
        """
        Save trained model to file
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'training_history': self.training_history
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath):
        """
        Load trained model from file
        
        Args:
            filepath: Path to the saved model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data.get('scaler')
        self.feature_names = model_data.get('feature_names')
        self.target_name = model_data.get('target_name')
        self.training_history = model_data.get('training_history', [])
    
    def get_model_summary(self):
        """
        Get summary of trained model
        
        Returns:
            dict: Model summary
        """
        if self.model is None:
            return {"status": "No model trained"}
        
        summary = {
            "model_type": type(self.model).__name__,
            "n_estimators": getattr(self.model, 'n_estimators', None),
            "max_depth": getattr(self.model, 'max_depth', None),
            "min_samples_split": getattr(self.model, 'min_samples_split', None),
            "min_samples_leaf": getattr(self.model, 'min_samples_leaf', None),
            "n_features": getattr(self.model, 'n_features_in_', None),
            "feature_names": self.feature_names,
            "target_name": self.target_name
        }
        
        return summary
