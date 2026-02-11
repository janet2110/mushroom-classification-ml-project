import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report, roc_curve
)
import seaborn as sns
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="🍄 Mushroom Classification ML App",
    page_icon="🍄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
    }
    .title-text {
        color: #2c3e50;
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 0.5rem;
    }
    .subtitle-text {
        color: #34495e;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .student-info {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        margin: 20px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
    }
    .model-card {
        background: white;
        border-left: 5px solid #667eea;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #667eea;
        color: white;
        border-radius: 5px 5px 0 0;
        padding: 10px 20px;
        font-weight: bold;
    }
    .stTabs [aria-selected="true"] {
        background-color: #764ba2;
    }
    </style>
""", unsafe_allow_html=True)

# Header with student information
st.markdown('<h1 class="title-text">🍄 Mushroom Classification Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">Machine Learning Assignment 2 - BITS Pilani M.Tech (AIML/DSE)</p>', unsafe_allow_html=True)

st.markdown("""
    <div class="student-info">
        <h2 style="margin: 0; font-size: 1.8rem;">👨‍🎓 JANET DEVARAJ</h2>
        <p style="margin: 5px 0; font-size: 1.1rem;"><strong>BITS ID:</strong> 2025AA05835</p>
        <p style="margin: 5px 0; font-size: 1rem;"><strong>Email:</strong> 2025aa05835@wilp.bits-pilani.ac.in</p>
        <p style="margin: 5px 0; font-size: 0.9rem;"><em>Work Integrated Learning Programmes Division</em></p>
    </div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/en/d/d3/BITS_Pilani-Logo.svg", width=200)
    st.markdown("### 📊 Navigation")
    st.info("Select a tab above to explore different sections of the application.")
    
    st.markdown("---")
    st.markdown("### 🎯 Quick Info")
    st.markdown("""
    - **Dataset**: Mushroom Classification (UCI)
    - **Total Features**: 22
    - **Total Samples**: 8124
    - **Classes**: Edible (e) / Poisonous (p)
    - **Models**: 6 Classification Algorithms
    """)
    
    st.markdown("---")
    st.markdown("### 🔗 Useful Links")
    st.markdown("[📚 Dataset Source](https://archive.ics.uci.edu/ml/datasets/mushroom)")
    st.markdown("[📖 Assignment Details](https://www.bits-pilani.ac.in)")

# Load models function
@st.cache_resource
def load_models():
    models = {}
    model_names = ['logistic_regression', 'decision_tree', 'knn', 
                   'naive_bayes', 'random_forest', 'xgboost']
    
    for name in model_names:
        try:
            with open(f'saved_models/{name}.pkl', 'rb') as f:
                models[name] = pickle.load(f)
        except FileNotFoundError:
            st.warning(f"Model {name} not found. Please train the models first.")
            return None
    
    return models

@st.cache_data
def load_label_encoders():
    try:
        with open('saved_models/label_encoders.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

@st.cache_data
def load_feature_names():
    try:
        with open('saved_models/feature_names.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

# Create tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Home", "📤 Upload Data", "🤖 Model Selection", "📊 Evaluation Metrics", "📈 Visualizations"
])

# Tab 1: Home
with tab1:
    st.markdown("## 🏠 Welcome to the Mushroom Classification Dashboard")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="model-card">
        <h3>🎯 Problem Statement</h3>
        <p>This application demonstrates a binary classification task to predict whether a mushroom is 
        <strong>edible</strong> or <strong>poisonous</strong> based on its physical characteristics.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="model-card">
        <h3>📊 Dataset Description</h3>
        <ul>
        <li><strong>Source:</strong> UCI Machine Learning Repository</li>
        <li><strong>Total Instances:</strong> 8124 mushroom samples</li>
        <li><strong>Total Features:</strong> 22 categorical attributes</li>
        <li><strong>Target Classes:</strong> Binary (Edible/Poisonous)</li>
        <li><strong>Missing Values:</strong> Some features have missing data (handled during preprocessing)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="model-card">
        <h3>🤖 Implemented Models</h3>
        <ol>
        <li><strong>Logistic Regression</strong> - Linear classification baseline</li>
        <li><strong>Decision Tree</strong> - Rule-based tree classifier</li>
        <li><strong>K-Nearest Neighbors (KNN)</strong> - Instance-based learning</li>
        <li><strong>Naive Bayes</strong> - Probabilistic classifier</li>
        <li><strong>Random Forest</strong> - Ensemble of decision trees</li>
        <li><strong>XGBoost</strong> - Gradient boosting ensemble</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="model-card">
        <h3>📋 Evaluation Metrics</h3>
        <ul>
        <li>Accuracy</li>
        <li>AUC Score</li>
        <li>Precision</li>
        <li>Recall</li>
        <li>F1 Score</li>
        <li>Matthews Correlation Coefficient (MCC)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.info("👈 Navigate through the tabs above to explore dataset upload, model selection, evaluation metrics, and visualizations!")

# Tab 2: Upload Data
with tab2:
    st.markdown("## 📤 Upload Test Dataset")
    st.markdown("Upload a CSV file containing mushroom features for prediction.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv", key="file_upload")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! Shape: {df.shape}")
            
            st.markdown("### 📋 Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Samples", df.shape[0], delta=None)
            with col2:
                st.metric("Total Features", df.shape[1], delta=None)
            with col3:
                if 'class' in df.columns:
                    st.metric("Classes", df['class'].nunique(), delta=None)
            
            st.session_state['uploaded_data'] = df
            
            # Dataset statistics
            st.markdown("### 📊 Dataset Statistics")
            st.dataframe(df.describe(), use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
    else:
        st.info("ℹ️ Please upload a CSV file to begin. You can use the test_data.csv from the repository.")
        
        # Option to load sample data
        if st.button("🔄 Load Sample Test Data"):
            try:
                df = pd.read_csv('test_data.csv')
                st.session_state['uploaded_data'] = df
                st.success(f"✅ Sample data loaded! Shape: {df.shape}")
                st.dataframe(df.head(10), use_container_width=True)
            except FileNotFoundError:
                st.warning("⚠️ Sample test data not found. Please upload your own CSV file.")

# Tab 3: Model Selection
with tab3:
    st.markdown("## 🤖 Select and Run Classification Model")
    
    if 'uploaded_data' not in st.session_state:
        st.warning("⚠️ Please upload data in the 'Upload Data' tab first!")
    else:
        models = load_models()
        
        if models is None:
            st.error("❌ Models not found. Please train the models first using the Jupyter notebook.")
        else:
            model_options = {
                'Logistic Regression': 'logistic_regression',
                'Decision Tree': 'decision_tree',
                'K-Nearest Neighbors': 'knn',
                'Naive Bayes': 'naive_bayes',
                'Random Forest': 'random_forest',
                'XGBoost': 'xgboost'
            }
            
            selected_model_name = st.selectbox(
                "🎯 Choose a classification model:",
                list(model_options.keys()),
                key="model_select"
            )
            
            selected_model_key = model_options[selected_model_name]
            model = models[selected_model_key]
            
            st.markdown(f"""
            <div class="model-card">
            <h3>Selected Model: {selected_model_name}</h3>
            <p>Click the button below to make predictions on the uploaded dataset.</p>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("🚀 Run Prediction", key="predict_btn", type="primary"):
                with st.spinner(f"Running {selected_model_name}..."):
                    df = st.session_state['uploaded_data']
                    
                    # Separate features and target
                    if 'class' in df.columns:
                        X_test = df.drop('class', axis=1)
                        y_test = df['class']
                        has_labels = True
                    else:
                        X_test = df
                        has_labels = False
                    
                    # Make predictions
                    predictions = model.predict(X_test)
                    
                    # Display predictions
                    st.success("✅ Predictions completed!")
                    
                    result_df = X_test.copy()
                    result_df['Predicted_Class'] = predictions
                    
                    if has_labels:
                        result_df['Actual_Class'] = y_test.values
                        result_df['Correct'] = (predictions == y_test.values)
                    
                    st.markdown("### 🎯 Prediction Results")
                    st.dataframe(result_df.head(20), use_container_width=True)
                    
                    # Prediction summary
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Predictions", len(predictions))
                    with col2:
                        edible_count = np.sum(predictions == 0)
                        st.metric("Predicted Edible", edible_count)
                    with col3:
                        poisonous_count = np.sum(predictions == 1)
                        st.metric("Predicted Poisonous", poisonous_count)
                    
                    if has_labels:
                        accuracy = accuracy_score(y_test, predictions)
                        st.markdown(f"### 🎯 Model Accuracy: **{accuracy:.4f}** ({accuracy*100:.2f}%)")
                    
                    # Store results
                    st.session_state['predictions'] = predictions
                    st.session_state['selected_model'] = selected_model_name
                    if has_labels:
                        st.session_state['y_test'] = y_test

# Tab 4: Evaluation Metrics
with tab4:
    st.markdown("## 📊 Model Evaluation Metrics")
    
    # Load pre-computed results
    try:
        results_df = pd.read_csv('model_comparison.csv')
        
        st.markdown("### 📋 Complete Model Comparison Table")
        
        # Style the dataframe
        styled_df = results_df.style.background_gradient(
            cmap='RdYlGn', subset=['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']
        ).format({
            'Accuracy': '{:.4f}',
            'AUC': '{:.4f}',
            'Precision': '{:.4f}',
            'Recall': '{:.4f}',
            'F1': '{:.4f}',
            'MCC': '{:.4f}'
        })
        
        st.dataframe(styled_df, use_container_width=True, height=300)
        
        # Best model for each metric
        st.markdown("### 🏆 Best Performing Models")
        
        metrics = ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']
        cols = st.columns(3)
        
        for idx, metric in enumerate(metrics):
            with cols[idx % 3]:
                best_idx = results_df[metric].idxmax()
                best_model = results_df.loc[best_idx, 'Model']
                best_value = results_df.loc[best_idx, metric]
                
                st.markdown(f"""
                <div class="metric-card" style="text-align: center;">
                <h4 style="color: #667eea; margin-bottom: 5px;">{metric}</h4>
                <h2 style="color: #2c3e50; margin: 5px 0;">{best_value:.4f}</h2>
                <p style="color: #7f8c8d; margin-top: 5px;"><strong>{best_model}</strong></p>
                </div>
                """, unsafe_allow_html=True)
        
        # Model observations
        st.markdown("### 📝 Model Performance Observations")
        
        observations = {
            'Logistic Regression': "Provides a strong baseline with good interpretability. Performance is solid across all metrics, making it suitable for initial deployment.",
            'Decision Tree': "Shows excellent performance with high accuracy and interpretability. However, may be prone to overfitting on complex datasets.",
            'K-Nearest Neighbors': "Demonstrates competitive performance but may be computationally expensive for large-scale predictions.",
            'Naive Bayes': "Efficient and fast algorithm with decent performance. Works well despite the independence assumption between features.",
            'Random Forest': "Ensemble method showing robust performance with reduced overfitting compared to single decision trees. Excellent balance of accuracy and generalization.",
            'XGBoost': "Top-performing model with superior metrics across the board. Gradient boosting provides excellent predictive power and handles feature interactions effectively."
        }
        
        for model, observation in observations.items():
            with st.expander(f"🔍 {model}"):
                st.write(observation)
                if model in results_df['Model'].values:
                    model_metrics = results_df[results_df['Model'] == model].iloc[0]
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Accuracy", f"{model_metrics['Accuracy']:.4f}")
                        st.metric("Precision", f"{model_metrics['Precision']:.4f}")
                    with col2:
                        st.metric("AUC", f"{model_metrics['AUC']:.4f}")
                        st.metric("Recall", f"{model_metrics['Recall']:.4f}")
                    with col3:
                        st.metric("F1", f"{model_metrics['F1']:.4f}")
                        st.metric("MCC", f"{model_metrics['MCC']:.4f}")
        
    except FileNotFoundError:
        st.error("❌ Model comparison results not found. Please run the Jupyter notebook first to train all models.")
    
    # Runtime predictions metrics
    if 'predictions' in st.session_state and 'y_test' in st.session_state:
        st.markdown("---")
        st.markdown(f"### 🎯 Current Model Performance: {st.session_state['selected_model']}")
        
        y_test = st.session_state['y_test']
        predictions = st.session_state['predictions']
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        mcc = matthews_corrcoef(y_test, predictions)
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        metrics_display = [
            ("Accuracy", accuracy, "📊"),
            ("Precision", precision, "🎯"),
            ("Recall", recall, "📈"),
            ("F1 Score", f1, "⚖️"),
            ("MCC", mcc, "🔢")
        ]
        
        for col, (name, value, emoji) in zip([col1, col2, col3, col4, col5], metrics_display):
            with col:
                st.markdown(f"""
                <div style="background: white; padding: 15px; border-radius: 10px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                <h4 style="margin: 0; color: #667eea;">{emoji} {name}</h4>
                <h2 style="margin: 10px 0; color: #2c3e50;">{value:.4f}</h2>
                </div>
                """, unsafe_allow_html=True)
        
        # Confusion Matrix
        st.markdown("### 🎭 Confusion Matrix")
        cm = confusion_matrix(y_test, predictions)
        
        fig = px.imshow(cm, 
                        labels=dict(x="Predicted", y="Actual", color="Count"),
                        x=['Edible', 'Poisonous'],
                        y=['Edible', 'Poisonous'],
                        color_continuous_scale='Blues',
                        text_auto=True)
        fig.update_layout(title=f"Confusion Matrix - {st.session_state['selected_model']}")
        st.plotly_chart(fig, use_container_width=True)
        
        # Classification Report
        st.markdown("### 📄 Detailed Classification Report")
        report = classification_report(y_test, predictions, 
                                      target_names=['Edible', 'Poisonous'],
                                      output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.background_gradient(cmap='RdYlGn'), use_container_width=True)

# Tab 5: Visualizations
with tab5:
    st.markdown("## 📈 Performance Visualizations")
    
    try:
        results_df = pd.read_csv('model_comparison.csv')
        
        # Metrics comparison chart
        st.markdown("### 📊 All Metrics Comparison")
        
        metrics_to_plot = ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 'MCC']
        
        fig = go.Figure()
        
        for metric in metrics_to_plot:
            fig.add_trace(go.Bar(
                name=metric,
                x=results_df['Model'],
                y=results_df[metric],
                text=results_df[metric].round(4),
                textposition='auto',
            ))
        
        fig.update_layout(
            title='Model Performance Across All Metrics',
            xaxis_title='Models',
            yaxis_title='Score',
            barmode='group',
            height=500,
            template='plotly_white',
            font=dict(size=12),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Radar chart for model comparison
        st.markdown("### 🎯 Model Performance Radar Chart")
        
        selected_models = st.multiselect(
            "Select models to compare:",
            results_df['Model'].tolist(),
            default=results_df['Model'].tolist()[:3]
        )
        
        if selected_models:
            fig = go.Figure()
            
            for model in selected_models:
                model_data = results_df[results_df['Model'] == model].iloc[0]
                values = [model_data[metric] for metric in metrics_to_plot]
                values.append(values[0])  # Close the radar chart
                
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=metrics_to_plot + [metrics_to_plot[0]],
                    name=model,
                    fill='toself'
                ))
            
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                title="Radar Chart Comparison",
                height=600
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Heatmap of all metrics
        st.markdown("### 🔥 Performance Heatmap")
        
        heatmap_data = results_df.set_index('Model')[metrics_to_plot]
        
        fig = px.imshow(heatmap_data.T,
                       labels=dict(x="Model", y="Metric", color="Score"),
                       x=heatmap_data.index,
                       y=metrics_to_plot,
                       color_continuous_scale='RdYlGn',
                       aspect="auto",
                       text_auto='.4f')
        
        fig.update_layout(
            title='Performance Heatmap - All Models vs All Metrics',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Box plot for metric distribution
        st.markdown("### 📦 Metric Distribution Across Models")
        
        melted_df = results_df.melt(id_vars=['Model'], 
                                    value_vars=metrics_to_plot,
                                    var_name='Metric', 
                                    value_name='Score')
        
        fig = px.box(melted_df, x='Metric', y='Score', color='Metric',
                    points="all",
                    title="Distribution of Metrics Across All Models")
        
        fig.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
    except FileNotFoundError:
        st.error("❌ Visualization data not found. Please run the Jupyter notebook first.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; color: white;">
<h3>🎓 Machine Learning Assignment 2</h3>
<p><strong>Submitted by:</strong> JANET DEVARAJ (2025AA05835)</p>
<p><strong>Course:</strong> M.Tech (AIML/DSE) - BITS Pilani</p>
<p><strong>Work Integrated Learning Programmes Division</strong></p>
<p style="margin-top: 10px; font-size: 0.9rem;">© 2026 All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)
