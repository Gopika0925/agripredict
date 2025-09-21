import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from scipy import stats

class DataProcessor:
    """Data preprocessing utilities for agricultural data"""
    
    def __init__(self):
        self.label_encoders = {}
    
    def handle_missing_values(self, df, numeric_strategy='median', categorical_strategy='mode', fill_value=None):
        """
        Handle missing values in the dataset
        
        Args:
            df: pandas DataFrame
            numeric_strategy: 'mean', 'median', or 'mode'
            categorical_strategy: 'mode' or 'constant'
            fill_value: value to use for constant strategy
        
        Returns:
            pandas DataFrame with missing values handled
        """
        df_processed = df.copy()
        
        # Handle numeric columns
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df_processed[col].isnull().sum() > 0:
                if numeric_strategy == 'mean':
                    fill_val = df_processed[col].mean()
                elif numeric_strategy == 'median':
                    fill_val = df_processed[col].median()
                elif numeric_strategy == 'mode':
                    fill_val = df_processed[col].mode().iloc[0] if not df_processed[col].mode().empty else 0
                else:
                    fill_val = 0  # Default fallback
                
                df_processed[col].fillna(fill_val, inplace=True)
        
        # Handle categorical columns
        categorical_columns = df_processed.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if df_processed[col].isnull().sum() > 0:
                if categorical_strategy == 'mode':
                    fill_val = df_processed[col].mode().iloc[0] if not df_processed[col].mode().empty else 'Unknown'
                elif categorical_strategy == 'constant':
                    fill_val = fill_value if fill_value is not None else 'Unknown'
                else:
                    fill_val = 'Unknown'  # Default fallback
                
                df_processed[col].fillna(fill_val, inplace=True)
        
        return df_processed
    
    def remove_outliers(self, df, factor=1.5):
        """
        Remove outliers using IQR method
        
        Args:
            df: pandas DataFrame
            factor: IQR multiplier for outlier detection
        
        Returns:
            pandas DataFrame with outliers removed
        """
        df_processed = df.copy()
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            Q1 = df_processed[col].quantile(0.25)
            Q3 = df_processed[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - factor * IQR
            upper_bound = Q3 + factor * IQR
            
            # Keep rows within bounds
            mask = (df_processed[col] >= lower_bound) & (df_processed[col] <= upper_bound)
            df_processed = df_processed[mask]
        
        return df_processed.reset_index(drop=True)
    
    def encode_categorical(self, df):
        """
        Encode categorical variables using Label Encoding
        
        Args:
            df: pandas DataFrame
        
        Returns:
            tuple: (encoded DataFrame, dict of label encoders)
        """
        df_processed = df.copy()
        label_encoders = {}
        
        categorical_columns = df_processed.select_dtypes(include=['object']).columns
        
        for col in categorical_columns:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            label_encoders[col] = le
        
        return df_processed, label_encoders
    
    def create_features(self, df):
        """
        Create additional features from existing data
        
        Args:
            df: pandas DataFrame
        
        Returns:
            pandas DataFrame with new features
        """
        df_processed = df.copy()
        
        # Example feature engineering for agricultural data
        if 'RICE AREA (1000 ha)' in df_processed.columns and 'RICE PRODUCTION (1000 tons)' in df_processed.columns:
            # Create productivity ratio
            df_processed['RICE_PRODUCTIVITY'] = (
                df_processed['RICE PRODUCTION (1000 tons)'] / 
                df_processed['RICE AREA (1000 ha)'].replace(0, np.nan)
            )
        
        if 'WHEAT AREA (1000 ha)' in df_processed.columns and 'WHEAT PRODUCTION (1000 tons)' in df_processed.columns:
            df_processed['WHEAT_PRODUCTIVITY'] = (
                df_processed['WHEAT PRODUCTION (1000 tons)'] / 
                df_processed['WHEAT AREA (1000 ha)'].replace(0, np.nan)
            )
        
        # Year-based features if Year column exists
        if 'Year' in df_processed.columns:
            df_processed['YEARS_SINCE_1966'] = df_processed['Year'] - 1966
            df_processed['DECADE'] = (df_processed['Year'] // 10) * 10
        
        return df_processed
    
    def get_feature_statistics(self, df):
        """
        Get comprehensive statistics for all features
        
        Args:
            df: pandas DataFrame
        
        Returns:
            dict: Feature statistics
        """
        stats_dict = {}
        
        for col in df.columns:
            if df[col].dtype in [np.number]:
                stats_dict[col] = {
                    'type': 'numeric',
                    'mean': df[col].mean(),
                    'median': df[col].median(),
                    'std': df[col].std(),
                    'min': df[col].min(),
                    'max': df[col].max(),
                    'missing_count': df[col].isnull().sum(),
                    'missing_percentage': (df[col].isnull().sum() / len(df)) * 100
                }
            else:
                stats_dict[col] = {
                    'type': 'categorical',
                    'unique_count': df[col].nunique(),
                    'most_frequent': df[col].mode().iloc[0] if not df[col].mode().empty else None,
                    'missing_count': df[col].isnull().sum(),
                    'missing_percentage': (df[col].isnull().sum() / len(df)) * 100
                }
        
        return stats_dict
