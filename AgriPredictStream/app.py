import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import io
import warnings
warnings.filterwarnings('ignore')

from utils.data_processor import DataProcessor
from utils.model_trainer import ModelTrainer
from utils.visualizations import Visualizer

# Page configuration
st.set_page_config(
    page_title="Agricultural Yield Prediction",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for agricultural theme
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #2E7D32;
    text-align: center;
    margin-bottom: 2rem;
}
.section-header {
    font-size: 1.5rem;
    color: #388E3C;
    margin-top: 2rem;
    margin-bottom: 1rem;
    border-bottom: 2px solid #C8E6C9;
    padding-bottom: 0.5rem;
}
.metric-card {
    background-color: #F1F8E9;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #4CAF50;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🌾 Agricultural Yield Prediction System</h1>', unsafe_allow_html=True)
    st.markdown("### Predictive Analytics for Chhattisgarh Agriculture Data")
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'processed_data' not in st.session_state:
        st.session_state.processed_data = None
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'feature_names' not in st.session_state:
        st.session_state.feature_names = None
    if 'target_name' not in st.session_state:
        st.session_state.target_name = None
    if 'label_encoders' not in st.session_state:
        st.session_state.label_encoders = {}
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a section", [
        "📊 Data Upload & Exploration",
        "🔧 Data Preprocessing",
        "🎯 Feature Selection",
        "🤖 Model Training",
        "📈 Model Evaluation",
        "🔮 Make Predictions",
        "💾 Download Model"
    ])
    
    if page == "📊 Data Upload & Exploration":
        data_upload_section()
    elif page == "🔧 Data Preprocessing":
        data_preprocessing_section()
    elif page == "🎯 Feature Selection":
        feature_selection_section()
    elif page == "🤖 Model Training":
        model_training_section()
    elif page == "📈 Model Evaluation":
        model_evaluation_section()
    elif page == "🔮 Make Predictions":
        prediction_section()
    elif page == "💾 Download Model":
        download_model_section()

def data_upload_section():
    st.markdown('<div class="section-header">Data Upload & Exploration</div>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload your agricultural dataset (CSV)", type=['csv'])
    
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.session_state.data = data
            
            st.success(f"✅ Data uploaded successfully! Shape: {data.shape}")
            
            # Basic data info
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Records", data.shape[0])
            with col2:
                st.metric("Total Features", data.shape[1])
            with col3:
                st.metric("Missing Values", data.isnull().sum().sum())
            with col4:
                st.metric("Numeric Columns", len(data.select_dtypes(include=[np.number]).columns))
            
            # Display first few rows
            st.subheader("Data Preview")
            st.dataframe(data.head(10), use_container_width=True)
            
            # Data types and missing values
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Data Types")
                dtype_df = pd.DataFrame({
                    'Column': data.columns,
                    'Data Type': data.dtypes,
                    'Non-Null Count': data.count(),
                    'Null Count': data.isnull().sum()
                })
                st.dataframe(dtype_df, use_container_width=True)
            
            with col2:
                st.subheader("Missing Values Visualization")
                missing_data = data.isnull().sum()
                missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
                
                if len(missing_data) > 0:
                    fig = px.bar(
                        x=missing_data.values,
                        y=missing_data.index,
                        orientation='h',
                        title="Missing Values by Column",
                        labels={'x': 'Number of Missing Values', 'y': 'Columns'}
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("🎉 No missing values found in the dataset!")
            
            # Basic statistics
            st.subheader("Statistical Summary")
            numeric_data = data.select_dtypes(include=[np.number])
            if not numeric_data.empty:
                st.dataframe(numeric_data.describe(), use_container_width=True)
            
        except Exception as e:
            st.error(f"Error reading the CSV file: {str(e)}")
    else:
        st.info("Please upload a CSV file to begin the analysis.")

def data_preprocessing_section():
    st.markdown('<div class="section-header">Data Preprocessing</div>', unsafe_allow_html=True)
    
    if st.session_state.data is None:
        st.warning("Please upload data first in the 'Data Upload & Exploration' section.")
        return
    
    data = st.session_state.data.copy()
    processor = DataProcessor()
    
    st.subheader("Preprocessing Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Missing Value Treatment:**")
        numeric_strategy = st.selectbox("Numeric columns strategy", ["mean", "median", "mode"], index=1)
        categorical_strategy = st.selectbox("Categorical columns strategy", ["mode", "constant"], index=0)
        
        if categorical_strategy == "constant":
            fill_value = st.text_input("Fill value for categorical", "Unknown")
        else:
            fill_value = None
    
    with col2:
        st.write("**Feature Engineering:**")
        remove_outliers = st.checkbox("Remove outliers (IQR method)", value=False)
        outlier_factor = st.slider("Outlier factor", 1.0, 3.0, 1.5, 0.1) if remove_outliers else 1.5
    
    if st.button("🔧 Apply Preprocessing", type="primary"):
        with st.spinner("Processing data..."):
            try:
                # Handle missing values
                processed_data = processor.handle_missing_values(
                    data, numeric_strategy, categorical_strategy, fill_value
                )
                
                # Remove outliers if requested
                if remove_outliers:
                    processed_data = processor.remove_outliers(processed_data, outlier_factor)
                
                # Encode categorical variables
                processed_data, label_encoders = processor.encode_categorical(processed_data)
                
                st.session_state.processed_data = processed_data
                st.session_state.label_encoders = label_encoders
                
                st.success("✅ Data preprocessing completed successfully!")
                
                # Show before/after comparison
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Before Preprocessing")
                    st.metric("Shape", f"{data.shape[0]} × {data.shape[1]}")
                    st.metric("Missing Values", data.isnull().sum().sum())
                    st.metric("Categorical Columns", len(data.select_dtypes(include=['object']).columns))
                
                with col2:
                    st.subheader("After Preprocessing")
                    st.metric("Shape", f"{processed_data.shape[0]} × {processed_data.shape[1]}")
                    st.metric("Missing Values", processed_data.isnull().sum().sum())
                    st.metric("Categorical Columns", len(processed_data.select_dtypes(include=['object']).columns))
                
                # Show processed data preview
                st.subheader("Processed Data Preview")
                st.dataframe(processed_data.head(), use_container_width=True)
                
            except Exception as e:
                st.error(f"Error during preprocessing: {str(e)}")

def feature_selection_section():
    st.markdown('<div class="section-header">Feature Selection</div>', unsafe_allow_html=True)
    
    if st.session_state.processed_data is None:
        st.warning("Please complete data preprocessing first.")
        return
    
    data = st.session_state.processed_data
    
    # Target variable selection
    st.subheader("🎯 Select Target Variable")
    numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
    
    target_col = st.selectbox(
        "Choose the target variable (what you want to predict):",
        numeric_columns,
        help="Select the column you want to predict"
    )
    
    # Feature selection
    st.subheader("📊 Select Features")
    available_features = [col for col in data.columns if col != target_col]
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_features = st.multiselect(
            "Choose features for prediction:",
            available_features,
            default=available_features[:10] if len(available_features) > 10 else available_features,
            help="Select the columns to use as input features for the model"
        )
    
    with col2:
        st.write("**Quick Selection:**")
        if st.button("Select All Features"):
            selected_features = available_features
            st.rerun()
        
        if st.button("Select Numeric Only"):
            numeric_features = [col for col in available_features if col in numeric_columns]
            selected_features = numeric_features
            st.rerun()
    
    if selected_features and target_col:
        st.session_state.feature_names = selected_features
        st.session_state.target_name = target_col
        
        # Feature correlation analysis
        st.subheader("🔍 Feature Analysis")
        
        feature_data = data[selected_features + [target_col]]
        
        # Correlation with target
        correlations = feature_data.corr()[target_col].drop(target_col).sort_values(key=abs, ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Top Correlated Features:**")
            fig = px.bar(
                x=correlations.head(10).values,
                y=correlations.head(10).index,
                orientation='h',
                title=f"Correlation with {target_col}",
                color=correlations.head(10).values,
                color_continuous_scale="RdBu_r"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.write("**Feature Statistics:**")
            st.metric("Selected Features", len(selected_features))
            st.metric("Target Variable", target_col)
            st.metric("Data Points", len(feature_data))
            
            # Feature importance preview using correlation
            top_features = correlations.head(5).index.tolist()
            st.write("**Most Correlated Features:**")
            for i, feature in enumerate(top_features, 1):
                st.write(f"{i}. {feature} (r = {correlations[feature]:.3f})")
        
        # Display feature summary
        st.subheader("Selected Features Summary")
        feature_summary = feature_data.describe()
        st.dataframe(feature_summary, use_container_width=True)
        
        if st.button("✅ Confirm Feature Selection", type="primary"):
            st.success(f"✅ Feature selection confirmed! {len(selected_features)} features selected for predicting {target_col}")
    
    else:
        st.info("Please select at least one feature and a target variable.")

def model_training_section():
    st.markdown('<div class="section-header">Model Training</div>', unsafe_allow_html=True)
    
    if st.session_state.processed_data is None or st.session_state.feature_names is None:
        st.warning("Please complete feature selection first.")
        return
    
    data = st.session_state.processed_data
    features = st.session_state.feature_names
    target = st.session_state.target_name
    
    # Model parameters
    st.subheader("🤖 Model Configuration")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        n_estimators = st.slider("Number of Trees", 10, 500, 100, 10)
        max_depth = st.slider("Max Depth", 3, 50, 10, 1)
    
    with col2:
        test_size = st.slider("Test Set Size (%)", 10, 40, 20, 5) / 100
        random_state = st.number_input("Random State", 0, 1000, 42, 1)
    
    with col3:
        min_samples_split = st.slider("Min Samples Split", 2, 20, 2, 1)
        min_samples_leaf = st.slider("Min Samples Leaf", 1, 20, 1, 1)
    
    # Training button
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training Random Forest model..."):
            try:
                trainer = ModelTrainer()
                
                # Prepare data
                X = data[features]
                y = data[target]
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )
                
                # Train model
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                    n_jobs=-1
                )
                
                model.fit(X_train, y_train)
                
                # Store in session state
                st.session_state.model = model
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                
                # Make predictions
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)
                
                # Calculate metrics
                train_r2 = r2_score(y_train, y_pred_train)
                test_r2 = r2_score(y_test, y_pred_test)
                train_mse = mean_squared_error(y_train, y_pred_train)
                test_mse = mean_squared_error(y_test, y_pred_test)
                train_mae = mean_absolute_error(y_train, y_pred_train)
                test_mae = mean_absolute_error(y_test, y_pred_test)
                
                st.success("✅ Model trained successfully!")
                
                # Display results
                st.subheader("📊 Training Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Training Set Performance:**")
                    st.metric("R² Score", f"{train_r2:.4f}")
                    st.metric("MSE", f"{train_mse:.4f}")
                    st.metric("MAE", f"{train_mae:.4f}")
                
                with col2:
                    st.write("**Test Set Performance:**")
                    st.metric("R² Score", f"{test_r2:.4f}")
                    st.metric("MSE", f"{test_mse:.4f}")
                    st.metric("MAE", f"{test_mae:.4f}")
                
                # Feature importance
                st.subheader("🎯 Feature Importance")
                feature_importance = pd.DataFrame({
                    'Feature': features,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                fig = px.bar(
                    feature_importance.head(15),
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title="Top 15 Most Important Features",
                    color='Importance',
                    color_continuous_scale="Viridis"
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
                
                # Model summary
                st.subheader("📋 Model Summary")
                st.write(f"**Model Type:** Random Forest Regressor")
                st.write(f"**Training Samples:** {len(X_train)}")
                st.write(f"**Test Samples:** {len(X_test)}")
                st.write(f"**Features Used:** {len(features)}")
                st.write(f"**Target Variable:** {target}")
                
            except Exception as e:
                st.error(f"Error during training: {str(e)}")

def model_evaluation_section():
    st.markdown('<div class="section-header">Model Evaluation</div>', unsafe_allow_html=True)
    
    if st.session_state.model is None:
        st.warning("Please train a model first.")
        return
    
    model = st.session_state.model
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test
    y_train = st.session_state.y_train
    
    # Make predictions
    y_pred_test = model.predict(X_test)
    y_pred_train = model.predict(st.session_state.X_train)
    
    # Calculate metrics
    test_r2 = r2_score(y_test, y_pred_test)
    test_mse = mean_squared_error(y_test, y_pred_test)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    
    # Performance metrics
    st.subheader("📊 Model Performance Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "R² Score",
            f"{test_r2:.4f}",
            help="Coefficient of determination (higher is better, max = 1.0)"
        )
    
    with col2:
        st.metric(
            "Mean Squared Error",
            f"{test_mse:.4f}",
            help="Average of squared differences (lower is better)"
        )
    
    with col3:
        st.metric(
            "Mean Absolute Error",
            f"{test_mae:.4f}",
            help="Average of absolute differences (lower is better)"
        )
    
    # Visualization section
    st.subheader("📈 Model Evaluation Visualizations")
    
    visualizer = Visualizer()
    
    # Actual vs Predicted plot
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Actual vs Predicted Values**")
        fig = px.scatter(
            x=y_test,
            y=y_pred_test,
            title="Actual vs Predicted Values",
            labels={'x': f'Actual {st.session_state.target_name}', 'y': f'Predicted {st.session_state.target_name}'},
            trendline="ols"
        )
        
        # Add perfect prediction line
        min_val = min(y_test.min(), y_pred_test.min())
        max_val = max(y_test.max(), y_pred_test.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(dash='dash', color='red')
        ))
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.write("**Residual Plot**")
        residuals = y_test - y_pred_test
        fig = px.scatter(
            x=y_pred_test,
            y=residuals,
            title="Residual Plot",
            labels={'x': f'Predicted {st.session_state.target_name}', 'y': 'Residuals'}
        )
        
        # Add horizontal line at y=0
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance detailed analysis
    st.subheader("🎯 Detailed Feature Importance Analysis")
    
    feature_importance = pd.DataFrame({
        'Feature': st.session_state.feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    # Top features
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = px.bar(
            feature_importance.head(20),
            x='Importance',
            y='Feature',
            orientation='h',
            title="Feature Importance Ranking",
            color='Importance',
            color_continuous_scale="Plasma"
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.write("**Top 10 Features:**")
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
            st.write(f"{i}. **{row['Feature']}**")
            st.write(f"   Importance: {row['Importance']:.4f}")
            st.write("")
    
    # Distribution of predictions
    st.subheader("📊 Prediction Distribution Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(
            x=y_test,
            nbins=30,
            title=f"Distribution of Actual {st.session_state.target_name}",
            labels={'x': st.session_state.target_name, 'y': 'Frequency'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.histogram(
            x=y_pred_test,
            nbins=30,
            title=f"Distribution of Predicted {st.session_state.target_name}",
            labels={'x': st.session_state.target_name, 'y': 'Frequency'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Model interpretation
    st.subheader("🔍 Model Interpretation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Model Strengths:**")
        if test_r2 > 0.8:
            st.success("🎯 Excellent predictive performance (R² > 0.8)")
        elif test_r2 > 0.6:
            st.info("👍 Good predictive performance (R² > 0.6)")
        else:
            st.warning("⚠️ Moderate predictive performance (R² < 0.6)")
        
        # Feature diversity
        top_5_importance = feature_importance.head(5)['Importance'].sum()
        if top_5_importance < 0.8:
            st.success("🌟 Good feature diversity - not overly dependent on few features")
        else:
            st.warning("⚠️ High dependency on top features")
    
    with col2:
        st.write("**Recommendations:**")
        if test_r2 < 0.7:
            st.write("• Consider feature engineering")
            st.write("• Try hyperparameter tuning")
            st.write("• Collect more relevant data")
        
        if test_mse > test_mae * 2:
            st.write("• Check for outliers in predictions")
            st.write("• Consider robust scaling")
        
        st.write("• Monitor model performance over time")
        st.write("• Validate on new data regularly")

def prediction_section():
    st.markdown('<div class="section-header">Make Predictions</div>', unsafe_allow_html=True)
    
    if st.session_state.model is None:
        st.warning("Please train a model first.")
        return
    
    model = st.session_state.model
    features = st.session_state.feature_names
    target = st.session_state.target_name
    data = st.session_state.processed_data
    
    st.subheader("🔮 Single Prediction")
    
    # Create input form
    st.write("Enter values for the following features:")
    
    input_data = {}
    
    # Create input fields for each feature
    cols = st.columns(3)
    for i, feature in enumerate(features):
        col_idx = i % 3
        
        with cols[col_idx]:
            # Get feature statistics for better input ranges
            feature_stats = data[feature].describe()
            min_val = float(feature_stats['min'])
            max_val = float(feature_stats['max'])
            mean_val = float(feature_stats['mean'])
            
            # Determine input type based on data type
            if data[feature].dtype in ['int64', 'int32']:
                input_data[feature] = st.number_input(
                    f"{feature}",
                    min_value=int(min_val),
                    max_value=int(max_val),
                    value=int(mean_val),
                    step=1,
                    key=f"input_{feature}"
                )
            else:
                input_data[feature] = st.number_input(
                    f"{feature}",
                    min_value=min_val,
                    max_value=max_val,
                    value=mean_val,
                    step=0.01,
                    key=f"input_{feature}"
                )
    
    # Make prediction
    if st.button("🎯 Make Prediction", type="primary"):
        try:
            # Prepare input data
            input_df = pd.DataFrame([input_data])
            
            # Make prediction
            prediction = model.predict(input_df)[0]
            
            # Display result
            st.success(f"✅ Prediction completed!")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    f"Predicted {target}",
                    f"{prediction:.2f}",
                    help="Model prediction based on input features"
                )
            
            with col2:
                # Calculate prediction confidence based on feature importance
                feature_importance = model.feature_importances_
                confidence_score = np.mean(feature_importance)
                st.metric(
                    "Confidence Score",
                    f"{confidence_score:.3f}",
                    help="Based on feature importance distribution"
                )
            
            with col3:
                # Show similar historical values
                target_stats = data[target].describe()
                percentile = (prediction - target_stats['min']) / (target_stats['max'] - target_stats['min']) * 100
                st.metric(
                    "Historical Percentile",
                    f"{percentile:.1f}%",
                    help="Where this prediction ranks historically"
                )
            
            # Feature contribution analysis
            st.subheader("📊 Feature Contribution Analysis")
            
            feature_contributions = pd.DataFrame({
                'Feature': features,
                'Value': [input_data[f] for f in features],
                'Importance': model.feature_importances_,
                'Contribution': [input_data[f] * model.feature_importances_[i] for i, f in enumerate(features)]
            }).sort_values('Contribution', ascending=False)
            
            fig = px.bar(
                feature_contributions.head(10),
                x='Contribution',
                y='Feature',
                orientation='h',
                title="Top Contributing Features for This Prediction",
                color='Contribution',
                color_continuous_scale="RdYlBu_r"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
    
    # Batch prediction section
    st.subheader("📊 Batch Predictions")
    
    uploaded_file = st.file_uploader(
        "Upload CSV file for batch predictions",
        type=['csv'],
        help="Upload a CSV file with the same features as the training data"
    )
    
    if uploaded_file is not None:
        try:
            batch_data = pd.read_csv(uploaded_file)
            
            # Check if required features are present
            missing_features = set(features) - set(batch_data.columns)
            if missing_features:
                st.error(f"Missing required features: {missing_features}")
            else:
                # Select only required features
                batch_features = batch_data[features]
                
                if st.button("🚀 Generate Batch Predictions"):
                    with st.spinner("Generating predictions..."):
                        predictions = model.predict(batch_features)
                        
                        # Add predictions to the dataframe
                        batch_data[f'Predicted_{target}'] = predictions
                        
                        st.success(f"✅ Generated {len(predictions)} predictions!")
                        
                        # Display results
                        st.subheader("Prediction Results")
                        st.dataframe(batch_data, use_container_width=True)
                        
                        # Download option
                        csv_buffer = io.StringIO()
                        batch_data.to_csv(csv_buffer, index=False)
                        csv_string = csv_buffer.getvalue()
                        
                        st.download_button(
                            label="📥 Download Predictions CSV",
                            data=csv_string,
                            file_name=f"predictions_{target}.csv",
                            mime="text/csv"
                        )
                        
                        # Summary statistics
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Total Predictions", len(predictions))
                        with col2:
                            st.metric("Average Prediction", f"{np.mean(predictions):.2f}")
                        with col3:
                            st.metric("Prediction Range", f"{np.ptp(predictions):.2f}")
        
        except Exception as e:
            st.error(f"Error processing batch file: {str(e)}")

def download_model_section():
    st.markdown('<div class="section-header">Download Model</div>', unsafe_allow_html=True)
    
    if st.session_state.model is None:
        st.warning("Please train a model first.")
        return
    
    model = st.session_state.model
    
    st.subheader("💾 Model Export Options")
    
    # Model information
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Model Information:**")
        st.write(f"• Model Type: Random Forest Regressor")
        st.write(f"• Number of Trees: {model.n_estimators}")
        st.write(f"• Max Depth: {model.max_depth}")
        st.write(f"• Features: {len(st.session_state.feature_names)}")
        st.write(f"• Target: {st.session_state.target_name}")
    
    with col2:
        st.write("**Performance Metrics:**")
        if hasattr(st.session_state, 'y_test'):
            y_pred = model.predict(st.session_state.X_test)
            r2 = r2_score(st.session_state.y_test, y_pred)
            mse = mean_squared_error(st.session_state.y_test, y_pred)
            mae = mean_absolute_error(st.session_state.y_test, y_pred)
            
            st.write(f"• R² Score: {r2:.4f}")
            st.write(f"• MSE: {mse:.4f}")
            st.write(f"• MAE: {mae:.4f}")
    
    # Model package creation
    if st.button("📦 Package Model for Download", type="primary"):
        try:
            # Create model package
            model_package = {
                'model': model,
                'feature_names': st.session_state.feature_names,
                'target_name': st.session_state.target_name,
                'label_encoders': st.session_state.label_encoders,
                'model_info': {
                    'type': 'RandomForestRegressor',
                    'n_estimators': model.n_estimators,
                    'max_depth': model.max_depth,
                    'min_samples_split': model.min_samples_split,
                    'min_samples_leaf': model.min_samples_leaf
                }
            }
            
            # Serialize the model
            model_buffer = io.BytesIO()
            pickle.dump(model_package, model_buffer)
            model_buffer.seek(0)
            
            st.success("✅ Model package created successfully!")
            
            # Download button
            st.download_button(
                label="📥 Download Model Package",
                data=model_buffer.getvalue(),
                file_name=f"agriculture_model_{st.session_state.target_name}.pkl",
                mime="application/octet-stream",
                help="Download the complete model package including preprocessing components"
            )
            
            # Usage instructions
            st.subheader("📝 Usage Instructions")
            
            st.code("""
# Load and use the downloaded model:

import pickle
import pandas as pd

# Load the model package
with open('agriculture_model_[target].pkl', 'rb') as f:
    package = pickle.load(f)

model = package['model']
feature_names = package['feature_names']
target_name = package['target_name']
label_encoders = package['label_encoders']

# Make predictions on new data
new_data = pd.DataFrame({...})  # Your new data
predictions = model.predict(new_data[feature_names])

print(f"Predictions for {target_name}:", predictions)
            """, language="python")
            
        except Exception as e:
            st.error(f"Error creating model package: {str(e)}")
    
    # Feature importance export
    st.subheader("📊 Export Feature Importance")
    
    if st.button("📈 Export Feature Importance"):
        try:
            feature_importance = pd.DataFrame({
                'Feature': st.session_state.feature_names,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            csv_buffer = io.StringIO()
            feature_importance.to_csv(csv_buffer, index=False)
            csv_string = csv_buffer.getvalue()
            
            st.download_button(
                label="📥 Download Feature Importance CSV",
                data=csv_string,
                file_name=f"feature_importance_{st.session_state.target_name}.csv",
                mime="text/csv"
            )
            
            st.dataframe(feature_importance, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error exporting feature importance: {str(e)}")

if __name__ == "__main__":
    main()
