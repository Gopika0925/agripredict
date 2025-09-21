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
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import io
import warnings
warnings.filterwarnings('ignore')

from weather_data_processor import WeatherDataProcessor

# Page configuration
st.set_page_config(
    page_title="Weather Data Analysis Platform",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for weather theme
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #1565C0;
    text-align: center;
    margin-bottom: 2rem;
}
.section-header {
    font-size: 1.5rem;
    color: #1976D2;
    margin-top: 2rem;
    margin-bottom: 1rem;
    border-bottom: 2px solid #BBDEFB;
    padding-bottom: 0.5rem;
}
.metric-card {
    background-color: #E3F2FD;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #2196F3;
    margin: 0.5rem 0;
}
.weather-info {
    background-color: #F3E5F5;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #9C27B0;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🌤️ Weather Data Analysis Platform</h1>', unsafe_allow_html=True)
    st.markdown("### Interactive Analytics for Weather Patterns and Predictions")
    
    # Initialize session state
    if 'weather_data' not in st.session_state:
        st.session_state.weather_data = None
    if 'processed_data' not in st.session_state:
        st.session_state.processed_data = None
    if 'weather_model' not in st.session_state:
        st.session_state.weather_model = None
    if 'feature_names' not in st.session_state:
        st.session_state.feature_names = None
    if 'target_name' not in st.session_state:
        st.session_state.target_name = None
    if 'label_encoders' not in st.session_state:
        st.session_state.label_encoders = {}
    
    # Sidebar for navigation
    st.sidebar.title("🌤️ Navigation")
    page = st.sidebar.selectbox("Choose a section", [
        "📊 Data Upload & Overview",
        "🔍 Exploratory Data Analysis", 
        "🎯 Feature Engineering",
        "🤖 Machine Learning Model",
        "📈 Model Performance",
        "🔮 Weather Predictions",
        "💾 Download & Export"
    ])
    
    if page == "📊 Data Upload & Overview":
        data_upload_section()
    elif page == "🔍 Exploratory Data Analysis":
        exploratory_analysis_section()
    elif page == "🎯 Feature Engineering":
        feature_engineering_section()
    elif page == "🤖 Machine Learning Model":
        model_training_section()
    elif page == "📈 Model Performance":
        model_evaluation_section()
    elif page == "🔮 Weather Predictions":
        prediction_section()
    elif page == "💾 Download & Export":
        download_section()

def data_upload_section():
    st.markdown('<div class="section-header">Data Upload & Weather Overview</div>', unsafe_allow_html=True)
    
    # Option to use sample data or upload
    data_source = st.radio("Choose data source:", 
                          ["Upload your own weather CSV", "Use sample weather data"])
    
    if data_source == "Use sample weather data":
        # Load the provided weather dataset
        try:
            processor = WeatherDataProcessor()
            data = processor.load_weather_data('attached_assets/weather_1757933383677.csv')
            st.session_state.weather_data = data
            
            st.success("✅ Sample weather data loaded successfully!")
            display_weather_overview(data)
            
        except Exception as e:
            st.error(f"Error loading sample data: {str(e)}")
    
    else:
        uploaded_file = st.file_uploader("Upload your weather dataset (CSV)", type=['csv'])
        
        if uploaded_file is not None:
            try:
                processor = WeatherDataProcessor()
                data = pd.read_csv(uploaded_file)
                
                # Try to process as weather data
                if 'Date' in data.columns:
                    data = processor.extract_temporal_features(data)
                
                st.session_state.weather_data = data
                st.success(f"✅ Data uploaded successfully! Shape: {data.shape}")
                display_weather_overview(data)
                
            except Exception as e:
                st.error(f"Error reading the CSV file: {str(e)}")
        else:
            st.info("Please select a data source to begin the analysis.")

def display_weather_overview(data):
    """Display weather data overview"""
    
    # Basic data metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{data.shape[0]:,}")
    with col2:
        st.metric("Features", data.shape[1])
    with col3:
        st.metric("Missing Values", data.isnull().sum().sum())
    with col4:
        date_range = (data['Date'].max() - data['Date'].min()).days if 'Date' in data.columns else 0
        st.metric("Date Range (days)", date_range)
    
    # Weather-specific overview
    if 'Temperature (C)' in data.columns:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Avg Temperature", f"{data['Temperature (C)'].mean():.1f}°C")
        with col2:
            st.metric("Min Temperature", f"{data['Temperature (C)'].min():.1f}°C")
        with col3:
            st.metric("Max Temperature", f"{data['Temperature (C)'].max():.1f}°C")
    
    # Data preview
    st.subheader("Weather Data Preview")
    st.dataframe(data.head(10), use_container_width=True)
    
    # Weather summary
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Weather Conditions")
        if 'Summary' in data.columns:
            weather_counts = data['Summary'].value_counts().head(10)
            fig = px.bar(x=weather_counts.values, y=weather_counts.index, 
                        orientation='h', title="Most Common Weather Conditions")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Temperature Distribution")
        if 'Temperature (C)' in data.columns:
            fig = px.histogram(data, x='Temperature (C)', nbins=50, 
                             title="Temperature Distribution")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

def exploratory_analysis_section():
    st.markdown('<div class="section-header">Exploratory Data Analysis</div>', unsafe_allow_html=True)
    
    if st.session_state.weather_data is None:
        st.warning("Please upload weather data first.")
        return
    
    data = st.session_state.weather_data
    
    # Analysis options
    analysis_type = st.selectbox("Choose analysis type:", [
        "Time Series Analysis",
        "Correlation Analysis", 
        "Distribution Analysis",
        "Weather Pattern Analysis"
    ])
    
    if analysis_type == "Time Series Analysis":
        time_series_analysis(data)
    elif analysis_type == "Correlation Analysis":
        correlation_analysis(data)
    elif analysis_type == "Distribution Analysis":
        distribution_analysis(data)
    elif analysis_type == "Weather Pattern Analysis":
        weather_pattern_analysis(data)

def time_series_analysis(data):
    """Time series analysis of weather data"""
    st.subheader("📈 Time Series Analysis")
    
    if 'Date' not in data.columns:
        st.error("Date column not found in the data.")
        return
    
    # Select variable for time series
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    selected_var = st.selectbox("Select variable for time series:", numeric_cols)
    
    # Time aggregation
    time_agg = st.selectbox("Time aggregation:", ["Hourly", "Daily", "Monthly"])
    
    if selected_var:
        if time_agg == "Daily":
            daily_data = data.groupby(data['Date'].dt.date)[selected_var].mean().reset_index()
            fig = px.line(daily_data, x='Date', y=selected_var, 
                         title=f"Daily {selected_var} Over Time")
        elif time_agg == "Monthly":
            monthly_data = data.groupby(data['Date'].dt.to_period('M'))[selected_var].mean().reset_index()
            monthly_data['Date'] = monthly_data['Date'].dt.to_timestamp()
            fig = px.line(monthly_data, x='Date', y=selected_var,
                         title=f"Monthly {selected_var} Over Time")
        else:
            fig = px.line(data.head(1000), x='Date', y=selected_var,
                         title=f"Hourly {selected_var} Over Time (First 1000 records)")
        
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

def correlation_analysis(data):
    """Correlation analysis of weather variables"""
    st.subheader("🔗 Correlation Analysis")
    
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove datetime-related columns for cleaner correlation
    weather_vars = [col for col in numeric_cols if col not in ['year', 'day', 'hour', 'day_of_week', 'day_of_year']]
    
    if len(weather_vars) < 2:
        st.error("Not enough numeric variables for correlation analysis.")
        return
    
    # Calculate correlation matrix
    corr_matrix = data[weather_vars].corr()
    
    # Plot correlation heatmap
    fig = px.imshow(corr_matrix, 
                    title="Weather Variables Correlation Matrix",
                    color_continuous_scale="RdBu_r",
                    aspect="auto")
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    # Strongest correlations
    st.subheader("Strongest Correlations")
    correlations = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            var1, var2 = corr_matrix.columns[i], corr_matrix.columns[j]
            corr_val = corr_matrix.iloc[i, j]
            correlations.append((var1, var2, corr_val))
    
    correlations.sort(key=lambda x: abs(x[2]), reverse=True)
    
    for var1, var2, corr_val in correlations[:10]:
        st.write(f"**{var1}** ↔ **{var2}**: {corr_val:.3f}")

def distribution_analysis(data):
    """Distribution analysis of weather variables"""
    st.subheader("📊 Distribution Analysis")
    
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    weather_vars = [col for col in numeric_cols if col not in ['year', 'day', 'hour', 'day_of_week', 'day_of_year']]
    
    selected_vars = st.multiselect("Select variables to analyze:", weather_vars, default=weather_vars[:4])
    
    if selected_vars:
        for i, var in enumerate(selected_vars):
            if i % 2 == 0:
                col1, col2 = st.columns(2)
            
            current_col = col1 if i % 2 == 0 else col2
            with current_col:
                fig = px.histogram(data, x=var, nbins=50, title=f"Distribution of {var}")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

def weather_pattern_analysis(data):
    """Weather pattern analysis"""
    st.subheader("🌦️ Weather Pattern Analysis")
    
    # Seasonal analysis
    if 'season' in data.columns and 'Temperature (C)' in data.columns:
        st.write("**Seasonal Temperature Patterns**")
        seasonal_temp = data.groupby('season')['Temperature (C)'].agg(['mean', 'min', 'max']).reset_index()
        
        fig = go.Figure()
        fig.add_trace(go.Bar(x=seasonal_temp['season'], y=seasonal_temp['mean'], 
                           name='Average', marker_color='lightblue'))
        fig.update_layout(title="Average Temperature by Season", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Hourly patterns
    if 'hour' in data.columns and 'Temperature (C)' in data.columns:
        st.write("**Daily Temperature Patterns**")
        hourly_temp = data.groupby('hour')['Temperature (C)'].mean().reset_index()
        
        fig = px.line(hourly_temp, x='hour', y='Temperature (C)',
                     title="Average Temperature by Hour of Day")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def feature_engineering_section():
    st.markdown('<div class="section-header">Feature Engineering</div>', unsafe_allow_html=True)
    
    if st.session_state.weather_data is None:
        st.warning("Please upload weather data first.")
        return
    
    data = st.session_state.weather_data.copy()
    processor = WeatherDataProcessor()
    
    st.subheader("🔧 Data Preprocessing Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Missing Value Treatment:**")
        numeric_strategy = st.selectbox("Numeric columns strategy", ["median", "mean", "zero"], index=0)
        categorical_strategy = st.selectbox("Categorical columns strategy", ["mode", "unknown"], index=0)
    
    with col2:
        st.write("**Feature Creation:**")
        create_weather_features = st.checkbox("Create weather-derived features", value=True)
        encode_categories = st.checkbox("Encode categorical variables", value=True)
    
    if st.button("🚀 Process Weather Data", type="primary"):
        with st.spinner("Processing weather data..."):
            try:
                # Handle missing values
                processed_data = processor.handle_missing_values(data, numeric_strategy, categorical_strategy)
                
                # Create weather features
                if create_weather_features:
                    processed_data = processor.create_weather_features(processed_data)
                
                # Encode categorical variables
                if encode_categories:
                    processed_data, label_encoders = processor.encode_categorical_weather(processed_data)
                    st.session_state.label_encoders = label_encoders
                
                st.session_state.processed_data = processed_data
                
                st.success("✅ Weather data processing completed successfully!")
                
                # Show before/after comparison
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Before Processing")
                    st.metric("Shape", f"{data.shape[0]} × {data.shape[1]}")
                    st.metric("Missing Values", data.isnull().sum().sum())
                
                with col2:
                    st.subheader("After Processing")
                    st.metric("Shape", f"{processed_data.shape[0]} × {processed_data.shape[1]}")
                    st.metric("Missing Values", processed_data.isnull().sum().sum())
                
                # Show processed data preview
                st.subheader("Processed Data Preview")
                st.dataframe(processed_data.head(), use_container_width=True)
                
                # Show new features created
                new_features = [col for col in processed_data.columns if col not in data.columns]
                if new_features:
                    st.subheader("New Features Created")
                    st.write(", ".join(new_features))
                
            except Exception as e:
                st.error(f"Error during processing: {str(e)}")

def model_training_section():
    st.markdown('<div class="section-header">Machine Learning Model</div>', unsafe_allow_html=True)
    
    if st.session_state.processed_data is None:
        st.warning("Please complete feature engineering first.")
        return
    
    data = st.session_state.processed_data
    processor = WeatherDataProcessor()
    
    # Target variable selection
    st.subheader("🎯 Select Target Variable")
    numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
    
    # Suggest common weather prediction targets
    suggested_targets = [col for col in numeric_columns if 'Temperature' in col or 'Humidity' in col or 'Pressure' in col]
    
    target_col = st.selectbox(
        "Choose the weather parameter to predict:",
        numeric_columns,
        index=numeric_columns.index(suggested_targets[0]) if suggested_targets else 0,
        help="Select the weather parameter you want to predict"
    )
    
    # Feature selection
    st.subheader("📊 Select Features")
    try:
        X, y, available_features = processor.prepare_ml_features(data, target_col)
        
        selected_features = st.multiselect(
            "Choose features for prediction:",
            available_features,
            default=available_features[:15] if len(available_features) > 15 else available_features,
            help="Select the input features for the model"
        )
        
        if selected_features and target_col:
            st.session_state.feature_names = selected_features
            st.session_state.target_name = target_col
            
            # Model parameters
            st.subheader("🤖 Model Configuration")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                n_estimators = st.slider("Number of Trees", 10, 200, 100, 10)
                max_depth = st.slider("Max Depth", 3, 30, 10, 1)
            
            with col2:
                test_size = st.slider("Test Set Size (%)", 10, 40, 20, 5) / 100
                random_state = st.number_input("Random State", 0, 1000, 42, 1)
            
            with col3:
                min_samples_split = st.slider("Min Samples Split", 2, 20, 2, 1)
                min_samples_leaf = st.slider("Min Samples Leaf", 1, 20, 1, 1)
            
            # Training button
            if st.button("🚀 Train Weather Model", type="primary"):
                with st.spinner("Training Random Forest model..."):
                    try:
                        # Prepare data
                        X_selected = X[selected_features]
                        
                        # Split data
                        X_train, X_test, y_train, y_test = train_test_split(
                            X_selected, y, test_size=test_size, random_state=random_state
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
                        st.session_state.weather_model = model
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
                        
                        st.success("✅ Weather model trained successfully!")
                        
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
                            'Feature': selected_features,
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
                        
                    except Exception as e:
                        st.error(f"Error during training: {str(e)}")
        else:
            st.info("Please select features and a target variable.")
            
    except Exception as e:
        st.error(f"Error preparing features: {str(e)}")

def model_evaluation_section():
    st.markdown('<div class="section-header">Model Performance</div>', unsafe_allow_html=True)
    
    if st.session_state.weather_model is None:
        st.warning("Please train a model first.")
        return
    
    model = st.session_state.weather_model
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
    
    # Actual vs Predicted plot
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Actual vs Predicted Values**")
        fig = px.scatter(
            x=y_test,
            y=y_pred_test,
            title="Actual vs Predicted Values",
            labels={'x': f'Actual {st.session_state.target_name}', 'y': f'Predicted {st.session_state.target_name}'}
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

def prediction_section():
    st.markdown('<div class="section-header">Weather Predictions</div>', unsafe_allow_html=True)
    
    if st.session_state.weather_model is None:
        st.warning("Please train a model first.")
        return
    
    model = st.session_state.weather_model
    feature_names = st.session_state.feature_names
    target_name = st.session_state.target_name
    processed_data = st.session_state.processed_data
    
    st.subheader("🔮 Make Weather Predictions")
    st.write(f"**Predicting:** {target_name}")
    
    # Create input interface for predictions
    st.write("**Adjust the weather parameters below:**")
    
    input_data = {}
    
    # Create sliders for each feature
    cols = st.columns(3)
    for i, feature in enumerate(feature_names):
        with cols[i % 3]:
            if feature in processed_data.columns:
                min_val = float(processed_data[feature].min())
                max_val = float(processed_data[feature].max())
                mean_val = float(processed_data[feature].mean())
                
                input_data[feature] = st.slider(
                    f"{feature}",
                    min_value=min_val,
                    max_value=max_val,
                    value=mean_val,
                    step=(max_val - min_val) / 100
                )
    
    # Make prediction
    if st.button("🎯 Predict Weather", type="primary"):
        try:
            # Prepare input data
            input_df = pd.DataFrame([input_data])
            
            # Make prediction
            prediction = model.predict(input_df)[0]
            
            # Display prediction
            st.success("✅ Prediction Complete!")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown(f"""
                <div class="weather-info">
                <h3>🌤️ Weather Prediction Result</h3>
                <h2>Predicted {target_name}: {prediction:.2f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.write("**Input Parameters:**")
                for feature, value in input_data.items():
                    st.write(f"**{feature}:** {value:.2f}")
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")

def download_section():
    st.markdown('<div class="section-header">Download & Export</div>', unsafe_allow_html=True)
    
    if st.session_state.weather_model is None:
        st.warning("Please train a model first.")
        return
    
    model = st.session_state.weather_model
    
    st.subheader("💾 Download Trained Model")
    
    # Model summary
    st.write("**Model Summary:**")
    st.write(f"- Model Type: Random Forest Regressor")
    st.write(f"- Target Variable: {st.session_state.target_name}")
    st.write(f"- Number of Features: {len(st.session_state.feature_names)}")
    st.write(f"- Training Samples: {len(st.session_state.X_train)}")
    
    # Download model
    if st.button("📥 Prepare Model Download"):
        try:
            # Create model package
            model_package = {
                'model': model,
                'feature_names': st.session_state.feature_names,
                'target_name': st.session_state.target_name,
                'label_encoders': st.session_state.label_encoders
            }
            
            # Serialize model
            model_bytes = pickle.dumps(model_package)
            
            st.download_button(
                label="🔽 Download Weather Model",
                data=model_bytes,
                file_name=f"weather_model_{st.session_state.target_name.replace(' ', '_')}.pkl",
                mime="application/octet-stream"
            )
            
            st.success("✅ Model ready for download!")
            
        except Exception as e:
            st.error(f"Error preparing download: {str(e)}")

if __name__ == "__main__":
    main()