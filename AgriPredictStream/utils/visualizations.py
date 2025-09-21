import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt

class Visualizer:
    """Visualization utilities for agricultural data analysis"""
    
    def __init__(self):
        self.color_palette = px.colors.qualitative.Set3
        self.agricultural_colors = {
            'primary': '#2E7D32',
            'secondary': '#388E3C',
            'accent': '#4CAF50',
            'background': '#F1F8E9',
            'text': '#1B5E20'
        }
    
    def plot_correlation_matrix(self, df, features=None, title="Correlation Matrix"):
        """
        Create correlation matrix heatmap
        
        Args:
            df: pandas DataFrame
            features: List of features to include
            title: Plot title
        
        Returns:
            plotly figure
        """
        if features is not None:
            df_corr = df[features]
        else:
            df_corr = df.select_dtypes(include=[np.number])
        
        correlation_matrix = df_corr.corr()
        
        fig = px.imshow(
            correlation_matrix,
            title=title,
            color_continuous_scale="RdBu_r",
            aspect="auto"
        )
        
        fig.update_layout(
            title_font_size=16,
            title_x=0.5
        )
        
        return fig
    
    def plot_feature_importance(self, importance_df, top_n=15, title="Feature Importance"):
        """
        Plot feature importance
        
        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
            top_n: Number of top features to show
            title: Plot title
        
        Returns:
            plotly figure
        """
        top_features = importance_df.head(top_n)
        
        fig = px.bar(
            top_features,
            x='importance',
            y='feature',
            orientation='h',
            title=title,
            color='importance',
            color_continuous_scale="Viridis"
        )
        
        fig.update_layout(
            yaxis={'categoryorder': 'total ascending'},
            title_font_size=16,
            title_x=0.5,
            height=500
        )
        
        return fig
    
    def plot_actual_vs_predicted(self, y_actual, y_predicted, title="Actual vs Predicted"):
        """
        Create actual vs predicted scatter plot
        
        Args:
            y_actual: Actual values
            y_predicted: Predicted values
            title: Plot title
        
        Returns:
            plotly figure
        """
        fig = px.scatter(
            x=y_actual,
            y=y_predicted,
            title=title,
            labels={'x': 'Actual Values', 'y': 'Predicted Values'},
            trendline="ols"
        )
        
        # Add perfect prediction line
        min_val = min(y_actual.min(), y_predicted.min())
        max_val = max(y_actual.max(), y_predicted.max())
        
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(dash='dash', color='red', width=2)
        ))
        
        fig.update_layout(
            title_font_size=16,
            title_x=0.5
        )
        
        return fig
    
    def plot_residuals(self, y_actual, y_predicted, title="Residual Plot"):
        """
        Create residual plot
        
        Args:
            y_actual: Actual values
            y_predicted: Predicted values
            title: Plot title
        
        Returns:
            plotly figure
        """
        residuals = y_actual - y_predicted
        
        fig = px.scatter(
            x=y_predicted,
            y=residuals,
            title=title,
            labels={'x': 'Predicted Values', 'y': 'Residuals'}
        )
        
        # Add horizontal line at y=0
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        
        fig.update_layout(
            title_font_size=16,
            title_x=0.5
        )
        
        return fig
    
    def plot_distribution(self, data, column, title=None, bins=30):
        """
        Plot distribution of a variable
        
        Args:
            data: pandas DataFrame or Series
            column: Column name (if DataFrame)
            title: Plot title
            bins: Number of bins
        
        Returns:
            plotly figure
        """
        if isinstance(data, pd.DataFrame):
            values = data[column]
            if title is None:
                title = f"Distribution of {column}"
        else:
            values = data
            if title is None:
                title = "Distribution"
        
        fig = px.histogram(
            x=values,
            nbins=bins,
            title=title,
            labels={'x': column if isinstance(data, pd.DataFrame) else 'Values', 'y': 'Frequency'}
        )
        
        fig.update_layout(
            title_font_size=16,
            title_x=0.5
        )
        
        return fig
    
    def plot_time_series(self, df, x_col, y_col, title=None, color_col=None):
        """
        Create time series plot
        
        Args:
            df: pandas DataFrame
            x_col: X-axis column (usually time)
            y_col: Y-axis column
            title: Plot title
            color_col: Column for color coding
        
        Returns:
            plotly figure
        """
        if title is None:
            title = f"{y_col} over {x_col}"
        
        if color_col:
            fig = px.line(
                df, x=x_col, y=y_col, color=color_col,
                title=title
            )
        else:
            fig = px.line(
                df, x=x_col, y=y_col,
                title=title
            )
        
        fig.update_layout(
            title_font_size=16,
            title_x=0.5
        )
        
        return fig
    
    def plot_box_plot(self, df, x_col, y_col, title=None):
        """
        Create box plot
        
        Args:
            df: pandas DataFrame
            x_col: X-axis column (categorical)
            y_col: Y-axis column (numerical)
            title: Plot title
        
        Returns:
            plotly figure
        """
        if title is None:
            title = f"{y_col} by {x_col}"
        
        fig = px.box(
            df, x=x_col, y=y_col,
            title=title
        )
        
        fig.update_layout(
            title_font_size=16,
            title_x=0.5
        )
        
        return fig
    
    def plot_metric_comparison(self, metrics_dict, title="Model Performance Metrics"):
        """
        Plot model performance metrics
        
        Args:
            metrics_dict: Dictionary of metrics
            title: Plot title
        
        Returns:
            plotly figure
        """
        metrics_df = pd.DataFrame(list(metrics_dict.items()), columns=['Metric', 'Value'])
        
        fig = px.bar(
            metrics_df,
            x='Metric',
            y='Value',
            title=title,
            color='Value',
            color_continuous_scale="RdYlGn"
        )
        
        fig.update_layout(
            title_font_size=16,
            title_x=0.5
        )
        
        return fig
    
    def create_dashboard_summary(self, df, target_col):
        """
        Create a summary dashboard with multiple plots
        
        Args:
            df: pandas DataFrame
            target_col: Target column name
        
        Returns:
            plotly figure with subplots
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                f'Distribution of {target_col}',
                f'{target_col} by Year',
                'Missing Values by Column',
                'Correlation with Target'
            ),
            specs=[
                [{"type": "histogram"}, {"type": "scatter"}],
                [{"type": "bar"}, {"type": "bar"}]
            ]
        )
        
        # Distribution of target
        fig.add_trace(
            go.Histogram(x=df[target_col], name=target_col),
            row=1, col=1
        )
        
        # Time series if Year column exists
        if 'Year' in df.columns:
            yearly_avg = df.groupby('Year')[target_col].mean().reset_index()
            fig.add_trace(
                go.Scatter(x=yearly_avg['Year'], y=yearly_avg[target_col], 
                          mode='lines+markers', name='Yearly Average'),
                row=1, col=2
            )
        
        # Missing values
        missing_data = df.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=True)
        if len(missing_data) > 0:
            fig.add_trace(
                go.Bar(x=missing_data.values, y=missing_data.index, 
                       orientation='h', name='Missing Values'),
                row=2, col=1
            )
        
        # Correlation with target
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        correlations = df[numeric_cols].corr()[target_col].drop(target_col)
        correlations = correlations.sort_values(key=abs, ascending=False).head(10)
        
        fig.add_trace(
            go.Bar(x=correlations.values, y=correlations.index, 
                   orientation='h', name='Correlation'),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text="Agricultural Data Dashboard",
            title_font_size=20,
            title_x=0.5,
            height=800,
            showlegend=False
        )
        
        return fig
