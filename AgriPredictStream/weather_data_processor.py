import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class WeatherDataProcessor:
    """Weather-specific data preprocessing utilities"""
    
    def __init__(self):
        self.label_encoders = {}
        self.datetime_features = ['hour', 'day', 'month', 'year', 'day_of_week']
    
    def load_weather_data(self, file_path):
        """
        Load weather data from CSV with proper datetime parsing
        
        Args:
            file_path: Path to weather CSV file
            
        Returns:
            pandas DataFrame with processed weather data
        """
        try:
            df = pd.read_csv(file_path)
            
            # Parse datetime column with specific format handling
            if 'Date' in df.columns:
                # Handle various datetime formats including timezone
                df['Date'] = pd.to_datetime(df['Date'], errors='coerce', utc=True)
                # Convert to local timezone if needed
                df['Date'] = df['Date'].dt.tz_convert(None)
            
            # Extract temporal features
            df = self.extract_temporal_features(df)
            
            return df
        except Exception as e:
            raise ValueError(f"Error loading weather data: {str(e)}")
    
    def extract_temporal_features(self, df):
        """
        Extract temporal features from datetime column
        
        Args:
            df: DataFrame with Date column
            
        Returns:
            DataFrame with additional temporal features
        """
        df_processed = df.copy()
        
        if 'Date' in df_processed.columns and pd.api.types.is_datetime64_any_dtype(df_processed['Date']):
            # Extract temporal components only if Date is properly parsed as datetime
            df_processed['hour'] = df_processed['Date'].dt.hour
            df_processed['day'] = df_processed['Date'].dt.day
            df_processed['month'] = df_processed['Date'].dt.month
            df_processed['year'] = df_processed['Date'].dt.year
            df_processed['day_of_week'] = df_processed['Date'].dt.dayofweek
            df_processed['day_of_year'] = df_processed['Date'].dt.dayofyear
            
            # Create time-based features
            df_processed['is_weekend'] = (df_processed['day_of_week'] >= 5).astype(int)
            df_processed['season'] = df_processed['month'].apply(self._get_season)
        elif 'Date' in df_processed.columns:
            # If Date column exists but isn't datetime, try to convert it
            df_processed['Date'] = pd.to_datetime(df_processed['Date'], errors='coerce', utc=True)
            df_processed['Date'] = df_processed['Date'].dt.tz_convert(None)
            # Recursively call this function
            return self.extract_temporal_features(df_processed)
            
        return df_processed
    
    def _get_season(self, month):
        """Map month to season"""
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'
    
    def handle_missing_values(self, df, numeric_strategy='median', categorical_strategy='mode'):
        """
        Handle missing values in weather data
        
        Args:
            df: pandas DataFrame
            numeric_strategy: Strategy for numeric columns
            categorical_strategy: Strategy for categorical columns
            
        Returns:
            DataFrame with missing values handled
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
                elif numeric_strategy == 'zero':
                    fill_val = 0
                else:
                    fill_val = df_processed[col].median()
                
                df_processed[col].fillna(fill_val, inplace=True)
        
        # Handle categorical columns
        categorical_columns = df_processed.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != 'Date' and df_processed[col].isnull().sum() > 0:
                if categorical_strategy == 'mode':
                    fill_val = df_processed[col].mode().iloc[0] if not df_processed[col].mode().empty else 'Unknown'
                else:
                    fill_val = 'Unknown'
                
                df_processed[col].fillna(fill_val, inplace=True)
        
        return df_processed
    
    def encode_categorical_weather(self, df):
        """
        Encode categorical weather variables
        
        Args:
            df: pandas DataFrame
            
        Returns:
            tuple: (encoded DataFrame, dict of label encoders)
        """
        df_processed = df.copy()
        label_encoders = {}
        
        # Weather-specific categorical columns to encode
        weather_categorical = ['Summary', 'Precip Type', 'Daily Summary', 'season']
        
        for col in weather_categorical:
            if col in df_processed.columns:
                le = LabelEncoder()
                df_processed[col + '_encoded'] = le.fit_transform(df_processed[col].astype(str))
                label_encoders[col] = le
        
        return df_processed, label_encoders
    
    def create_weather_features(self, df):
        """
        Create weather-specific derived features
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with new weather features
        """
        df_processed = df.copy()
        
        # Temperature-related features
        if 'Temperature (C)' in df_processed.columns and 'Apparent Temperature (C)' in df_processed.columns:
            df_processed['temp_difference'] = df_processed['Temperature (C)'] - df_processed['Apparent Temperature (C)']
            df_processed['temp_category'] = pd.cut(df_processed['Temperature (C)'], 
                                                 bins=[-50, 0, 10, 20, 30, 50], 
                                                 labels=['Very Cold', 'Cold', 'Mild', 'Warm', 'Hot'])
        
        # Wind-related features
        if 'Wind Speed (km/h)' in df_processed.columns:
            df_processed['wind_category'] = pd.cut(df_processed['Wind Speed (km/h)'], 
                                                 bins=[0, 5, 15, 30, 50, 100], 
                                                 labels=['Calm', 'Light', 'Moderate', 'Strong', 'Very Strong'])
        
        # Humidity categories
        if 'Humidity' in df_processed.columns:
            df_processed['humidity_category'] = pd.cut(df_processed['Humidity'], 
                                                     bins=[0, 0.3, 0.6, 0.8, 1.0], 
                                                     labels=['Low', 'Moderate', 'High', 'Very High'])
        
        # Pressure categories
        if 'Pressure (millibars)' in df_processed.columns:
            df_processed['pressure_category'] = pd.cut(df_processed['Pressure (millibars)'], 
                                                     bins=[900, 1000, 1013, 1030, 1100], 
                                                     labels=['Low', 'Below Normal', 'Normal', 'High'])
        
        # Heat index approximation (simplified)
        if 'Temperature (C)' in df_processed.columns and 'Humidity' in df_processed.columns:
            temp_f = df_processed['Temperature (C)'] * 9/5 + 32
            humidity_pct = df_processed['Humidity'] * 100
            df_processed['heat_index_approx'] = temp_f + 0.5 * humidity_pct
        
        return df_processed
    
    def get_weather_statistics(self, df):
        """
        Get comprehensive weather statistics
        
        Args:
            df: pandas DataFrame
            
        Returns:
            dict: Weather statistics
        """
        stats = {}
        
        # Temperature statistics
        if 'Temperature (C)' in df.columns:
            stats['temperature'] = {
                'mean': df['Temperature (C)'].mean(),
                'min': df['Temperature (C)'].min(),
                'max': df['Temperature (C)'].max(),
                'std': df['Temperature (C)'].std()
            }
        
        # Weather condition frequencies
        if 'Summary' in df.columns:
            stats['weather_conditions'] = df['Summary'].value_counts().to_dict()
        
        # Seasonal averages
        if 'season' in df.columns and 'Temperature (C)' in df.columns:
            stats['seasonal_temp'] = df.groupby('season')['Temperature (C)'].mean().to_dict()
        
        # Data quality metrics
        stats['data_quality'] = {
            'total_records': len(df),
            'missing_values': df.isnull().sum().sum(),
            'date_range': {
                'start': df['Date'].min() if 'Date' in df.columns else None,
                'end': df['Date'].max() if 'Date' in df.columns else None
            }
        }
        
        return stats
    
    def prepare_ml_features(self, df, target_column):
        """
        Prepare features for machine learning
        
        Args:
            df: pandas DataFrame
            target_column: Target variable for prediction
            
        Returns:
            tuple: (features DataFrame, target Series, feature names)
        """
        df_processed = df.copy()
        
        # Select numeric features and encoded categorical features
        feature_columns = []
        
        # Add numeric weather parameters
        numeric_weather_cols = [
            'Temperature (C)', 'Apparent Temperature (C)', 'Humidity', 
            'Wind Speed (km/h)', 'Wind Bearing (degrees)', 'Visibility (km)',
            'Pressure (millibars)', 'hour', 'day', 'month', 'year', 
            'day_of_week', 'day_of_year', 'is_weekend'
        ]
        
        for col in numeric_weather_cols:
            if col in df_processed.columns and col != target_column:
                feature_columns.append(col)
        
        # Add encoded categorical features
        encoded_cols = [col for col in df_processed.columns if col.endswith('_encoded')]
        feature_columns.extend(encoded_cols)
        
        # Add derived features if they exist
        derived_cols = ['temp_difference', 'heat_index_approx']
        for col in derived_cols:
            if col in df_processed.columns and col != target_column:
                feature_columns.append(col)
        
        # Remove duplicates and ensure target is not in features
        feature_columns = list(set(feature_columns))
        if target_column in feature_columns:
            feature_columns.remove(target_column)
        
        X = df_processed[feature_columns]
        y = df_processed[target_column]
        
        return X, y, feature_columns