"""
Additional Pages for Streamlit App
Additional page functions for Streamlit application
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import seaborn as sns
import matplotlib.pyplot as plt

def load_visualization_data(symbol, filename):
    """Load visualization data"""
    try:
        filepath = f'processed_data/visualization_data/{symbol}/{filename}'
        if filename.endswith('.json'):
            with open(filepath, 'r') as f:
                return json.load(f)
        else:
            return pd.read_csv(filepath)
    except:
        st.error(f"Unable to load {filename} data for {symbol}")
        return {} if filename.endswith('.json') else pd.DataFrame()

# Page 4: Feature Engineering
def show_feature_engineering_page(selected_stock):
    """Display feature engineering page"""
    st.markdown('<h1 class="main-header">🔧 Feature Engineering</h1>', unsafe_allow_html=True)
    
    # Load data
    enhanced_data = load_visualization_data(selected_stock, 'enhanced_features_data.csv')
    feature_metadata = load_visualization_data(selected_stock, 'feature_metadata.json')
    
    if enhanced_data.empty or not feature_metadata:
        st.error(f"Unable to load feature data for {selected_stock}")
        return
    
    st.markdown(f'<h2 class="sub-header">🎯 {selected_stock} Feature Engineering Analysis</h2>', unsafe_allow_html=True)
    
    # Feature overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Features", len(feature_metadata.get('selected_features', [])))
    
    with col2:
        price_features = len(feature_metadata.get('feature_categories', {}).get('price_features', []))
        st.metric("Price Features", price_features)
    
    with col3:
        tech_features = len(feature_metadata.get('feature_categories', {}).get('technical_features', []))
        st.metric("Technical Indicators", tech_features)
    
    with col4:
        emotion_features = len(feature_metadata.get('feature_categories', {}).get('emotion_features', []))
        st.metric("Emotion Features", emotion_features)
    
    # Feature category display
    st.markdown('<h3 class="sub-header">📊 Feature Category Distribution</h3>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        # Feature category pie chart
        categories = feature_metadata.get('feature_categories', {})
        if categories:
            category_counts = {k.replace('_features', ''): len(v) for k, v in categories.items()}
            
            fig_pie = go.Figure(data=[go.Pie(
                labels=list(category_counts.keys()),
                values=list(category_counts.values()),
                hole=0.4
            )])
            
            fig_pie.update_layout(
                title="Feature Category Distribution",
                height=400
            )
            
            st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Feature list
        st.markdown("### 📋 Selected Features List")
        
        for category, features in categories.items():
            if features:
                category_name = category.replace('_features', '').title()
                st.markdown(f"**{category_name} Features ({len(features)}):**")
                for feature in features[:5]:  # Show first 5
                    st.markdown(f"- {feature}")
                if len(features) > 5:
                    st.markdown(f"... and {len(features) - 5} more features")
                st.markdown("")
    
    # Feature correlation analysis
    st.markdown('<h3 class="sub-header">🔍 Feature Correlation Heatmap</h3>', unsafe_allow_html=True)
    
    # Select numeric features for correlation analysis
    numeric_features = enhanced_data.select_dtypes(include=[np.number]).columns.tolist()
    if 'price_direction' in numeric_features:
        numeric_features.remove('price_direction')
    
    # Limit number of features for visualization
    if len(numeric_features) > 15:
        # Select top 15 most important features
        selected_features = feature_metadata.get('selected_features', numeric_features)[:15]
        available_features = [f for f in selected_features if f in numeric_features]
    else:
        available_features = numeric_features
    
    if available_features:
        correlation_matrix = enhanced_data[available_features].corr()
        
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=correlation_matrix.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 8}
        ))
        
        fig_heatmap.update_layout(
            title="Feature Correlation Matrix",
            height=600,
            xaxis={'tickangle': 45}
        )
        
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Target variable relationship
    st.markdown('<h3 class="sub-header">🎯 Feature vs Target Variable Relationship</h3>', unsafe_allow_html=True)
    
    if 'price_direction' in enhanced_data.columns:
        # Select important features to analyze relationship with target
        important_features = available_features[:6] if available_features else []
        
        if important_features:
            fig_box = make_subplots(
                rows=2, cols=3,
                subplot_titles=important_features,
                vertical_spacing=0.1
            )
            
            for i, feature in enumerate(important_features):
                row = i // 3 + 1
                col = i % 3 + 1
                
                up_data = enhanced_data[enhanced_data['price_direction'] == 1][feature].dropna()
                down_data = enhanced_data[enhanced_data['price_direction'] == 0][feature].dropna()
                
                fig_box.add_trace(
                    go.Box(y=up_data, name="Up", marker_color='green', showlegend=(i==0)),
                    row=row, col=col
                )
                fig_box.add_trace(
                    go.Box(y=down_data, name="Down", marker_color='red', showlegend=(i==0)),
                    row=row, col=col
                )
            
            fig_box.update_layout(
                title="Feature Distribution by Price Direction",
                height=600
            )
            
            st.plotly_chart(fig_box, use_container_width=True)
    
    # Feature-Target Correlation Analysis
    st.markdown('<h3 class="sub-header">📊 Feature-Target Correlation Analysis</h3>', unsafe_allow_html=True)
    
    if 'price_direction' in enhanced_data.columns:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Calculate correlations with target
            correlations = []
            for feature in available_features:
                if feature in enhanced_data.columns:
                    corr = enhanced_data[feature].corr(enhanced_data['price_direction'])
                    if not pd.isna(corr):
                        correlations.append({'feature': feature, 'correlation': corr})
            
            if correlations:
                corr_df = pd.DataFrame(correlations)
                corr_df = corr_df.sort_values('correlation', key=abs, ascending=False).head(15)
                
                # Create correlation bar chart
                colors = ['green' if x > 0 else 'red' for x in corr_df['correlation']]
                
                fig_corr = go.Figure(data=[
                    go.Bar(
                        y=corr_df['feature'],
                        x=corr_df['correlation'],
                        orientation='h',
                        marker_color=colors,
                        text=corr_df['correlation'].round(3),
                        textposition='outside'
                    )
                ])
                
                fig_corr.update_layout(
                    title="Top 15 Feature Correlations with Price Direction",
                    xaxis_title="Correlation Coefficient",
                    yaxis_title="Feature",
                    height=600,
                    xaxis=dict(range=[-1, 1])
                )
                
                # Add significance lines
                fig_corr.add_vline(x=0.2, line_dash="dash", line_color="orange", 
                                 annotation_text="Moderate (+0.2)")
                fig_corr.add_vline(x=-0.2, line_dash="dash", line_color="orange", 
                                 annotation_text="Moderate (-0.2)")
                fig_corr.add_vline(x=0.3, line_dash="dash", line_color="green", 
                                 annotation_text="Strong (+0.3)")
                fig_corr.add_vline(x=-0.3, line_dash="dash", line_color="green", 
                                 annotation_text="Strong (-0.3)")
                
                st.plotly_chart(fig_corr, use_container_width=True)
        
        with col2:
            st.markdown("### 🏆 Top Predictive Features")
            
            if correlations:
                # Emotion features analysis
                emotion_features = [f for f in corr_df['feature'] if any(emotion in f.lower() 
                                   for emotion in ['fear', 'joy', 'anger', 'sadness', 'emotion'])]
                
                technical_features = [f for f in corr_df['feature'] if any(tech in f.lower() 
                                     for tech in ['rsi', 'macd', 'sma', 'bb', 'volume', 'price'])]
                
                st.markdown("**📊 Emotion Features:**")
                for feature in emotion_features[:5]:
                    corr_val = corr_df[corr_df['feature'] == feature]['correlation'].iloc[0]
                    if abs(corr_val) > 0.2:
                        st.success(f"✅ {feature}: {corr_val:.3f}")
                    elif abs(corr_val) > 0.1:
                        st.warning(f"🔶 {feature}: {corr_val:.3f}")
                    else:
                        st.info(f"ℹ️ {feature}: {corr_val:.3f}")
                
                st.markdown("**📈 Technical Features:**")
                for feature in technical_features[:5]:
                    corr_val = corr_df[corr_df['feature'] == feature]['correlation'].iloc[0]
                    if abs(corr_val) > 0.2:
                        st.success(f"✅ {feature}: {corr_val:.3f}")
                    elif abs(corr_val) > 0.1:
                        st.warning(f"🔶 {feature}: {corr_val:.3f}")
                    else:
                        st.info(f"ℹ️ {feature}: {corr_val:.3f}")
                
                # Hypothesis validation summary
                st.markdown("### 🎯 Hypothesis Validation")
                
                fear_features = [f for f in emotion_features if 'fear' in f.lower()]
                joy_features = [f for f in emotion_features if 'joy' in f.lower()]
                
                if fear_features:
                    fear_corr = corr_df[corr_df['feature'].isin(fear_features)]['correlation'].mean()
                    if fear_corr < -0.1:
                        st.success(f"✅ H1.1: Fear → Negative correlation ({fear_corr:.3f})")
                    else:
                        st.error(f"❌ H1.1: Fear correlation weak ({fear_corr:.3f})")
                
                if joy_features:
                    joy_corr = corr_df[corr_df['feature'].isin(joy_features)]['correlation'].mean()
                    if joy_corr > 0.1:
                        st.success(f"✅ H1.2: Joy → Positive correlation ({joy_corr:.3f})")
                    else:
                        st.error(f"❌ H1.2: Joy correlation weak ({joy_corr:.3f})")
    
    # Statistical Significance Testing
    st.markdown('<h3 class="sub-header">🔬 Statistical Significance Analysis</h3>', unsafe_allow_html=True)
    
    if 'price_direction' in enhanced_data.columns and len(enhanced_data) > 30:
        from scipy.stats import pearsonr, ttest_ind
        
        # Test key emotion features
        key_emotions = ['combined_fear_avg', 'combined_joy_avg', 'combined_anger_avg', 'combined_sadness_avg']
        available_key_emotions = [col for col in key_emotions if col in enhanced_data.columns]
        
        if available_key_emotions:
            significance_results = []
            
            for emotion in available_key_emotions:
                # Correlation test
                corr_coef, p_value = pearsonr(enhanced_data[emotion].dropna(), 
                                            enhanced_data.loc[enhanced_data[emotion].notna(), 'price_direction'])
                
                # Two-sample t-test
                up_emotion = enhanced_data[enhanced_data['price_direction'] == 1][emotion].dropna()
                down_emotion = enhanced_data[enhanced_data['price_direction'] == 0][emotion].dropna()
                
                if len(up_emotion) > 5 and len(down_emotion) > 5:
                    t_stat, t_p_value = ttest_ind(up_emotion, down_emotion)
                    
                    significance_results.append({
                        'Emotion': emotion.replace('combined_', '').replace('_avg', '').title(),
                        'Correlation': f"{corr_coef:.3f}",
                        'Corr P-value': f"{p_value:.4f}",
                        'T-test P-value': f"{t_p_value:.4f}",
                        'Significant': "✅ Yes" if min(p_value, t_p_value) < 0.05 else "❌ No"
                    })
            
            if significance_results:
                sig_df = pd.DataFrame(significance_results)
                st.dataframe(sig_df, use_container_width=True)
                
                # Summary
                significant_count = sum(1 for result in significance_results if result['Significant'] == "✅ Yes")
                st.info(f"""
                **Statistical Summary:**
                - {significant_count}/{len(significance_results)} emotion features show statistically significant relationship (p < 0.05)
                - Sample size: {len(enhanced_data)} observations
                - Tests performed: Pearson correlation + Two-sample t-test
                """)
        else:
            st.warning("Key emotion features not available for significance testing")

# Page 5: Model Training Journey
def show_model_training_page(selected_stock):
    """Display model training journey page"""
    st.markdown('<h1 class="main-header">🤖 Model Training Journey</h1>', unsafe_allow_html=True)
    
    # Load data
    model_summary = load_visualization_data(selected_stock, 'model_summary.json')
    
    if not model_summary:
        st.error(f"Unable to load model data for {selected_stock}")
        return
    
    st.markdown(f'<h2 class="sub-header">🎯 {selected_stock} Model Training Results</h2>', unsafe_allow_html=True)
    
    # Model performance comparison
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📊 Model Performance Comparison")
        
        # Prepare comparison data
        model_names = list(model_summary.keys())
        accuracy_scores = [model_summary[model]['accuracy'] for model in model_names]
        auc_scores = [model_summary[model].get('auc_score', 0) for model in model_names]
        
        # Create comparison chart
        fig_compare = go.Figure()
        
        fig_compare.add_trace(go.Bar(
            name='Accuracy',
            x=model_names,
            y=accuracy_scores,
            marker_color='lightblue',
            yaxis='y1'
        ))
        
        fig_compare.add_trace(go.Scatter(
            name='AUC Score',
            x=model_names,
            y=auc_scores,
            mode='lines+markers',
            marker_color='red',
            yaxis='y2'
        ))
        
        fig_compare.update_layout(
            title="Model Performance Comparison",
            xaxis_title="Model Type",
            yaxis=dict(title="Accuracy", side="left"),
            yaxis2=dict(title="AUC Score", side="right", overlaying="y"),
            height=400
        )
        
        st.plotly_chart(fig_compare, use_container_width=True)
    
    with col2:
        st.markdown("### 🏆 Best Model")
        
        best_model = max(model_summary.items(), key=lambda x: x[1]['accuracy'])
        best_name, best_info = best_model
        
        st.markdown(f"""
        **Model Type:** {best_name}
        
        **Performance Metrics:**
        - Accuracy: {best_info['accuracy']:.1%}
        - AUC Score: {best_info.get('auc_score', 0):.3f}
        - CV Mean: {best_info.get('cv_mean', 0):.3f}
        - CV Std: {best_info.get('cv_std', 0):.3f}
        """)
        
        # Display best parameters
        if 'best_params' in best_info and best_info['best_params']:
            st.markdown("**Best Hyperparameters:**")
            for param, value in best_info['best_params'].items():
                st.markdown(f"- {param}: {value}")
    
    # Cross-validation results
    st.markdown('<h3 class="sub-header">📊 Cross-validation Stability Analysis</h3>', unsafe_allow_html=True)
    
    cv_data = []
    for model_name, model_info in model_summary.items():
        cv_mean = model_info.get('cv_mean', 0)
        cv_std = model_info.get('cv_std', 0)
        cv_data.append({
            'Model': model_name,
            'CV_Mean': cv_mean,
            'CV_Std': cv_std,
            'CV_Lower': cv_mean - cv_std,
            'CV_Upper': cv_mean + cv_std
        })
    
    cv_df = pd.DataFrame(cv_data)
    
    fig_cv = go.Figure()
    
    for i, row in cv_df.iterrows():
        fig_cv.add_trace(go.Scatter(
            x=[row['Model'], row['Model']],
            y=[row['CV_Lower'], row['CV_Upper']],
            mode='lines',
            line=dict(width=10, color='lightblue'),
            showlegend=False
        ))
        
        fig_cv.add_trace(go.Scatter(
            x=[row['Model']],
            y=[row['CV_Mean']],
            mode='markers',
            marker=dict(size=12, color='red'),
            name='CV Mean' if i == 0 else "",
            showlegend=(i == 0)
        ))
    
    fig_cv.update_layout(
        title="Cross-validation Results (Mean ± Std)",
        xaxis_title="Model",
        yaxis_title="Accuracy",
        height=400
    )
    
    st.plotly_chart(fig_cv, use_container_width=True)
    
    # Model detailed information
    st.markdown('<h3 class="sub-header">📋 Model Detailed Information</h3>', unsafe_allow_html=True)
    
    selected_model = st.selectbox("Select model to view details", options=list(model_summary.keys()))
    
    if selected_model:
        model_info = model_summary[selected_model]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Performance Metrics:**")
            st.json({
                "Accuracy": f"{model_info['accuracy']:.4f}",
                "AUC Score": f"{model_info.get('auc_score', 0):.4f}",
                "CV Mean": f"{model_info.get('cv_mean', 0):.4f}",
                "CV Std": f"{model_info.get('cv_std', 0):.4f}"
            })
        
        with col2:
            st.markdown("**Hyperparameter Configuration:**")
            if 'best_params' in model_info:
                st.json(model_info['best_params'])
            else:
                st.info("No hyperparameter information")

# Page 6: Model Performance Deep-dive
def show_model_performance_page(selected_stock):
    """Display model performance deep-dive page"""
    st.markdown('<h1 class="main-header">📊 Model Performance Deep-dive Analysis</h1>', unsafe_allow_html=True)
    
    # Load data
    predictions = load_visualization_data(selected_stock, 'Ensemble_predictions.csv')
    feature_importance = load_visualization_data(selected_stock, 'Ensemble_feature_importance.csv')
    
    if predictions.empty:
        st.error(f"Unable to load prediction data for {selected_stock}")
        return
    
    st.markdown(f'<h2 class="sub-header">🎯 {selected_stock} Model Performance Analysis</h2>', unsafe_allow_html=True)
    
    # Performance metrics overview
    accuracy = (predictions['correct'] == 1).mean()
    precision = predictions[(predictions['predicted'] == 1) & (predictions['correct'] == 1)].shape[0] / predictions[predictions['predicted'] == 1].shape[0] if predictions[predictions['predicted'] == 1].shape[0] > 0 else 0
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Test Accuracy", f"{accuracy:.1%}")
    
    with col2:
        high_conf_correct = predictions[(predictions['correct'] == 1) & (predictions['confidence'] > 0.7)].shape[0]
        st.metric("High Confidence Correct", high_conf_correct)
    
    with col3:
        avg_confidence = predictions['confidence'].mean()
        st.metric("Average Confidence", f"{avg_confidence:.3f}")
    
    with col4:
        st.metric("Precision", f"{precision:.1%}")
    
    # Confusion matrix and prediction distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Confusion Matrix")
        
        # Calculate confusion matrix
        TP = len(predictions[(predictions['actual'] == 1) & (predictions['predicted'] == 1)])
        FP = len(predictions[(predictions['actual'] == 0) & (predictions['predicted'] == 1)])
        TN = len(predictions[(predictions['actual'] == 0) & (predictions['predicted'] == 0)])
        FN = len(predictions[(predictions['actual'] == 1) & (predictions['predicted'] == 0)])
        
        confusion_matrix = [[TN, FP], [FN, TP]]
        
        fig_heatmap = go.Figure(data=go.Heatmap(
            z=confusion_matrix,
            x=['Predicted Down', 'Predicted Up'],
            y=['Actual Down', 'Actual Up'],
            text=confusion_matrix,
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale='Blues'
        ))
        
        fig_heatmap.update_layout(
            title="Prediction Results Confusion Matrix",
            height=400
        )
        
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 Prediction Probability Distribution")
        
        fig_hist = go.Figure()
        
        # Probability distribution for correct predictions
        correct_probs = predictions[predictions['correct'] == 1]['probability']
        incorrect_probs = predictions[predictions['correct'] == 0]['probability']
        
        fig_hist.add_trace(go.Histogram(
            x=correct_probs,
            name='Correct Predictions',
            opacity=0.7,
            marker_color='green'
        ))
        
        fig_hist.add_trace(go.Histogram(
            x=incorrect_probs,
            name='Incorrect Predictions',
            opacity=0.7,
            marker_color='red'
        ))
        
        fig_hist.update_layout(
            title="Prediction Probability Distribution",
            xaxis_title="Prediction Probability",
            yaxis_title="Frequency",
            barmode='overlay',
            height=400
        )
        
        st.plotly_chart(fig_hist, use_container_width=True)
    
    # Feature importance analysis
    if not feature_importance.empty:
        st.markdown('<h3 class="sub-header">🔍 Feature Importance Ranking</h3>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Take top 15 most important features
            top_features = feature_importance.head(15)
            
            fig_importance = px.bar(
                top_features,
                x='importance',
                y='feature',
                orientation='h',
                title="Top 15 Feature Importance",
                labels={'importance': 'Importance Score', 'feature': 'Feature Name'}
            )
            
            fig_importance.update_layout(height=600)
            st.plotly_chart(fig_importance, use_container_width=True)
        
        with col2:
            st.markdown("### 📋 Importance Statistics")
            
            # Group by feature type
            feature_types = {
                'price': ['close', 'open', 'high', 'low', 'price'],
                'technical': ['rsi', 'macd', 'bb', 'sma', 'ema'],
                'emotion': ['anger', 'joy', 'fear', 'sadness', 'emotion'],
                'volume': ['volume'],
                'time': ['weekday', 'month', 'monday', 'friday']
            }
            
            type_importance = {}
            for feature_type, keywords in feature_types.items():
                matching_features = feature_importance[
                    feature_importance['feature'].str.lower().str.contains('|'.join(keywords), na=False)
                ]
                if not matching_features.empty:
                    type_importance[feature_type] = matching_features['importance'].sum()
            
            if type_importance:
                st.markdown("**Importance by Category:**")
                for ftype, importance in sorted(type_importance.items(), key=lambda x: x[1], reverse=True):
                    st.markdown(f"- {ftype.title()}: {importance:.3f}")
    
    # Prediction confidence analysis
    st.markdown('<h3 class="sub-header">🎯 Prediction Confidence Analysis</h3>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Confidence vs Accuracy")
        
        # Bin confidence levels
        predictions['confidence_bin'] = pd.cut(predictions['confidence'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        
        confidence_accuracy = predictions.groupby('confidence_bin').agg({
            'correct': ['mean', 'count']
        }).round(3)
        
        confidence_accuracy.columns = ['Accuracy', 'Sample Count']
        confidence_accuracy = confidence_accuracy.reset_index()
        
        fig_conf = px.bar(
            confidence_accuracy,
            x='confidence_bin',
            y='Accuracy',
            title='Accuracy by Confidence Intervals',
            text='Accuracy'
        )
        
        fig_conf.update_traces(texttemplate='%{text:.1%}', textposition='outside')
        st.plotly_chart(fig_conf, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 Confidence Statistics")
        
        st.dataframe(confidence_accuracy, use_container_width=True)
        
        # High confidence prediction analysis
        high_conf_data = predictions[predictions['confidence'] > 0.7]
        if not high_conf_data.empty:
            high_conf_accuracy = (high_conf_data['correct'] == 1).mean()
            st.success(f"High confidence (>0.7) prediction accuracy: {high_conf_accuracy:.1%}")
            st.info(f"High confidence prediction count: {len(high_conf_data)} / {len(predictions)}")

# Page 7: Case Studies
def show_case_studies_page():
    """Display case studies page"""
    st.markdown('<h1 class="main-header">🔍 Case Studies</h1>', unsafe_allow_html=True)
    
    # 加载案例数据
    try:
        case_studies = pd.read_csv('processed_data/streamlit_data/prediction_case_studies.csv')
        high_emotion_news = pd.read_csv('processed_data/streamlit_data/high_emotion_news_samples.csv')
        
        st.markdown('<h2 class="sub-header">📊 Prediction Case Analysis</h2>', unsafe_allow_html=True)
        
        # Case type selection
        case_type = st.selectbox(
            "Select Case Type",
            ["High Confidence Success Cases", "Low Confidence Error Cases", "All Cases"]
        )
        
        # Filter cases
        if case_type == "High Confidence Success Cases":
            filtered_cases = case_studies[case_studies['case_type'] == 'high_confidence_success']
        elif case_type == "Low Confidence Error Cases":
            filtered_cases = case_studies[case_studies['case_type'] == 'low_confidence_error']
        else:
            filtered_cases = case_studies
        
        if not filtered_cases.empty:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("### 📋 Case Details")
                
                # Display case table
                display_columns = ['symbol', 'actual', 'predicted', 'probability', 'confidence', 'case_type']
                available_columns = [col for col in display_columns if col in filtered_cases.columns]
                
                st.dataframe(
                    filtered_cases[available_columns].head(20),
                    use_container_width=True
                )
            
            with col2:
                st.markdown("### 📊 Case Statistics")
                
                # Statistics by stock
                case_by_stock = filtered_cases.groupby('symbol').size().reset_index(name='Case Count')
                
                fig_pie = px.pie(
                    case_by_stock,
                    values='Case Count',
                    names='symbol',
                    title='Case Distribution by Stock'
                )
                
                st.plotly_chart(fig_pie, use_container_width=True)
        
        # High emotion news cases
        st.markdown('<h2 class="sub-header">📰 High Emotion Intensity News Cases</h2>', unsafe_allow_html=True)
        
        if not high_emotion_news.empty:
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.markdown("### 📋 News Headlines and Emotion Analysis")
                
                # Select stock filter
                selected_stock_news = st.selectbox(
                    "Select stock to view news",
                    ["All"] + list(high_emotion_news['stock_symbol'].unique())
                )
                
                if selected_stock_news != "All":
                    display_news = high_emotion_news[high_emotion_news['stock_symbol'] == selected_stock_news]
                else:
                    display_news = high_emotion_news
                
                # Display news
                for idx, row in display_news.head(10).iterrows():
                    with st.expander(f"{row['stock_symbol']} - {row['date']} (Emotion Intensity: {row.get('emotion_intensity', 'N/A'):.3f})"): 
                        st.markdown(f"**Title:** {row['article_title']}")
                        st.markdown(f"**Dominant Emotion:** {row.get('dominant_emotion', 'N/A')}")
                        
                        # Emotion scores
                        emotion_cols = ['title_joy', 'title_anger', 'title_fear', 'title_sadness']
                        available_emotions = [col for col in emotion_cols if col in row]
                        
                        if available_emotions:
                            emotion_data = {col.replace('title_', ''): row[col] for col in available_emotions}
                            st.bar_chart(emotion_data)
            
            with col2:
                st.markdown("### 📊 Emotion Distribution")
                
                # Dominant emotion distribution
                if 'dominant_emotion' in high_emotion_news.columns:
                    emotion_dist = high_emotion_news['dominant_emotion'].value_counts()
                    
                    fig_emotion = px.bar(
                        x=emotion_dist.index,
                        y=emotion_dist.values,
                        title='Dominant Emotion Distribution',
                        labels={'x': 'Emotion Type', 'y': 'News Count'}
                    )
                    
                    st.plotly_chart(fig_emotion, use_container_width=True)
        
        # Model learning insights
        st.markdown('<h2 class="sub-header">🧠 Model Learning Insights</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### ✅ Model Strengths")
            st.success("""
            1. **Technical Indicator Effectiveness**: RSI, MACD and other technical indicators show importance in predictions
            2. **Emotion Signal Capture**: Able to identify extreme emotion impact on prices
            3. **Multi-model Ensemble**: Ensemble methods improve prediction stability
            4. **Feature Engineering**: Effective feature combinations enhance model performance
            """)
        
        with col2:
            st.markdown("### ⚠️ Improvement Areas")
            st.warning("""
            1. **Data Quality**: Need more high-quality emotion annotation data
            2. **Time Windows**: Can try different prediction time windows
            3. **External Factors**: Consider macroeconomic and industry factors
            4. **Real-time Processing**: Improve real-time data acquisition and processing
            """)
        
        # Business application recommendations
        st.markdown('<h2 class="sub-header">💼 Business Application Recommendations</h2>', unsafe_allow_html=True)
        
        st.info("""
        **Investment Strategy Applications:**
        
        1. **High Confidence Signals**: When model gives high confidence (>0.7) predictions, consider corresponding trading strategies
        2. **Emotion Extremes Monitoring**: Monitor periods with abnormally high emotion intensity, usually accompanied by larger price movements
        3. **Technical Confirmation**: Combine with traditional technical analysis indicators to confirm model signals
        4. **Risk Management**: Even high-accuracy models need appropriate risk control measures
        5. **Portfolio Application**: Different stocks show different model performance, can build portfolio strategies
        """)
        
    except Exception as e:
        st.error(f"Unable to load case study data: {str(e)}")