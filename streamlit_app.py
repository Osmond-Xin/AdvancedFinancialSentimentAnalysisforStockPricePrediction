"""
Advanced Financial Sentiment Analysis - Streamlit Visualization
Advanced Financial Sentiment Analysis Visualization Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Advanced Financial Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styles
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .success-metric {
        background: linear-gradient(90deg, #56ab2f 0%, #a8e6cf 100%);
    }
    .warning-metric {
        background: linear-gradient(90deg, #f093fb 0%, #f5576c 100%);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# Enhanced emotion calculation functions
def calculate_emotion_intensity(data):
    """统一的情感强度计算函数"""
    emotion_cols = ['combined_anger_avg', 'combined_disgust_avg', 'combined_fear_avg', 
                   'combined_joy_avg', 'combined_sadness_avg', 'combined_surprise_avg']
    
    available_cols = [col for col in emotion_cols if col in data.columns]
    
    if available_cols:
        # 基础情感强度（所有非中性情感的总和）
        data['emotion_intensity'] = data[available_cols].sum(axis=1)
        
        # 情感极性分数（正面vs负面）
        positive_emotions = ['combined_joy_avg', 'combined_surprise_avg']
        negative_emotions = ['combined_anger_avg', 'combined_fear_avg', 'combined_sadness_avg', 'combined_disgust_avg']
        
        pos_cols = [col for col in positive_emotions if col in data.columns]
        neg_cols = [col for col in negative_emotions if col in data.columns]
        
        data['emotion_polarity'] = (
            data[pos_cols].sum(axis=1) - data[neg_cols].sum(axis=1)
        )
        
        # 情感变化强度（相对前一天的变化）
        data['emotion_intensity_change'] = data['emotion_intensity'].diff().fillna(0)
        
        # 7日移动平均
        data['emotion_intensity_ma7'] = data['emotion_intensity'].rolling(7, min_periods=1).mean()
    else:
        data['emotion_intensity'] = 0
        data['emotion_polarity'] = 0
        data['emotion_intensity_change'] = 0
        data['emotion_intensity_ma7'] = 0
    
    return data

# Data loading functions
@st.cache_data
def load_model_results():
    """Load model results data"""
    try:
        return pd.read_csv('processed_data/enhanced_analysis_all_stocks_results.csv')
    except:
        st.error("Unable to load model results data")
        return pd.DataFrame()

@st.cache_data
def load_dashboard_summary():
    """Load dashboard summary data"""
    try:
        with open('processed_data/streamlit_data/dashboard_summary.json', 'r') as f:
            return json.load(f)
    except:
        st.error("Unable to load dashboard summary data")
        return {}

@st.cache_data
def load_stock_data(symbol):
    """Load specific stock price data"""
    try:
        return pd.read_csv(f'processed_data/streamlit_data/{symbol}_price_with_targets.csv')
    except:
        st.error(f"Unable to load {symbol} stock data")
        return pd.DataFrame()

@st.cache_data
def load_emotion_data(symbol=None):
    """Load emotion data with enhanced calculations"""
    try:
        if symbol:
            data = pd.read_csv(f'processed_data/streamlit_data/{symbol}_emotion_timeseries.csv')
        else:
            data = pd.read_csv('processed_data/streamlit_data/all_stocks_emotion_timeseries.csv')
        
        # Apply enhanced emotion calculations
        if not data.empty:
            data = calculate_emotion_intensity(data)
        
        return data
    except:
        if symbol:
            st.error(f"Unable to load {symbol} emotion data")
        else:
            st.error("Unable to load emotion data")
        return pd.DataFrame()

@st.cache_data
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

# Sidebar navigation
def create_sidebar():
    """Create sidebar navigation"""
    st.sidebar.markdown("# 📊 Navigation Menu")
    
    # Page selection
    pages = {
        "📊 Project Overview": "overview",
        "📈 Historical Data Explorer": "data_explorer", 
        "📰 Sentiment Analysis Review": "sentiment_analysis",
        "🔧 Feature Engineering": "feature_engineering",
        "🤖 Model Training Journey": "model_training",
        "📊 Model Performance Deep-dive": "model_performance",
        "🔍 Case Studies": "case_studies"
    }
    
    selected_page = st.sidebar.selectbox(
        "Select Page",
        options=list(pages.keys()),
        index=0
    )
    
    # Stock selector (for pages that need it)
    stocks = ['NVDA', 'TSLA', 'GOOG', 'AAPL', 'MSFT', 'AMZN']
    selected_stock = st.sidebar.selectbox(
        "Select Stock",
        options=stocks,
        index=0
    )
    
    # Time range control
    st.sidebar.markdown("### ⏰ Time Control")
    time_range = st.sidebar.selectbox(
        "Time Range",
        ["All", "Last 1 Year", "Last 6 Months", "Last 3 Months"],
        index=0
    )
    
    return pages[selected_page], selected_stock, time_range

# Page 1: Project Overview
def show_overview_page():
    """Display project overview page"""
    st.markdown('<h1 class="main-header">📊 Advanced Financial Sentiment Analysis System</h1>', unsafe_allow_html=True)
    
    # Load data
    model_results = load_model_results()
    dashboard_summary = load_dashboard_summary()
    
    if model_results.empty or not dashboard_summary:
        st.error("Data loading failed, please check data files")
        return
    
    # Top metric cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>📊 Analyzed Stocks</h3>
            <h2>{len(model_results)}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        target_achieved = len(model_results[model_results['achieved_target'] == True])
        card_class = "success-metric" if target_achieved >= 3 else "warning-metric"
        st.markdown(f"""
        <div class="metric-card {card_class}">
            <h3>🎯 Target Achieved</h3>
            <h2>{target_achieved}/6</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        best_accuracy = model_results['accuracy'].max()
        st.markdown(f"""
        <div class="metric-card">
            <h3>🏆 Best Accuracy</h3>
            <h2>{best_accuracy:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg_accuracy = model_results['accuracy'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>📈 Average Accuracy</h3>
            <h2>{avg_accuracy:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Main chart area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">📊 Stock Prediction Performance Comparison</h2>', unsafe_allow_html=True)
        
        # Accuracy comparison chart
        fig = go.Figure()
        
        colors = ['#2ecc71' if achieved else '#e74c3c' 
                 for achieved in model_results['achieved_target']]
        
        fig.add_trace(go.Bar(
            x=model_results['symbol'],
            y=model_results['accuracy'],
            marker_color=colors,
            text=[f'{acc:.1%}' for acc in model_results['accuracy']],
            textposition='outside',
            name='Prediction Accuracy'
        ))
        
        # Add target line
        fig.add_hline(y=0.6, line_dash="dash", line_color="red", 
                     annotation_text="Target Accuracy (60%)")
        
        fig.update_layout(
            title="Stock Prediction Accuracy Comparison",
            xaxis_title="Stock Symbol",
            yaxis_title="Accuracy",
            yaxis=dict(range=[0, max(0.8, model_results['accuracy'].max() + 0.05)]),
            showlegend=False,
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<h2 class="sub-header">🎯 Target Achievement Status</h2>', unsafe_allow_html=True)
        
        # Pie chart showing achievement status
        achieved_counts = model_results['achieved_target'].value_counts()
        
        fig_pie = go.Figure(data=[go.Pie(
            labels=['Achieved', 'Not Achieved'],
            values=[achieved_counts.get(True, 0), achieved_counts.get(False, 0)],
            hole=0.4,
            marker_colors=['#2ecc71', '#e74c3c']
        )])
        
        fig_pie.update_layout(
            title="60% Accuracy Target Achievement Rate",
            height=400
        )
        
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Detailed results table
    st.markdown('<h2 class="sub-header">📋 Detailed Results Table</h2>', unsafe_allow_html=True)
    
    # Format display table
    display_df = model_results.copy()
    display_df['Accuracy'] = display_df['accuracy'].apply(lambda x: f"{x:.1%}")
    display_df['Data Size'] = display_df['data_size']
    display_df['Feature Count'] = display_df['feature_count']
    display_df['Best Model'] = display_df['model_name']
    display_df['Achievement Status'] = display_df['achieved_target'].apply(lambda x: "✅ Achieved" if x else "❌ Not Achieved")
    
    st.dataframe(
        display_df[['symbol', 'Accuracy', 'Best Model', 'Data Size', 'Feature Count', 'Achievement Status']].rename(columns={'symbol': 'Stock Symbol'}),
        use_container_width=True
    )
    
    # System information
    st.markdown('<h2 class="sub-header">🔬 System Technical Information</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.info("""
        **🤖 Machine Learning Algorithms**
        - XGBoost Gradient Boosting
        - LightGBM Lightweight Gradient Boosting  
        - TensorFlow Neural Networks
        - Sklearn Multi-layer Perceptron
        - Ensemble Voting Classifier
        """)
    
    with col2:
        st.info("""
        **📊 Feature Engineering**
        - 7-dimensional emotion vector analysis
        - 20+ technical indicators calculation
        - Price momentum features
        - Emotion geometry features
        - Time series features
        """)

# Page 2: Historical Data Explorer
def show_data_explorer_page(selected_stock, time_range):
    """Display historical data explorer page"""
    st.markdown(f'<h1 class="main-header">📈 Historical Data Explorer - {selected_stock}</h1>', unsafe_allow_html=True)
    
    # Load data
    stock_data = load_stock_data(selected_stock)
    emotion_data = load_emotion_data(selected_stock)
    
    if stock_data.empty:
        st.error(f"Unable to load data for {selected_stock}")
        return
    
    # Data preprocessing
    stock_data['date'] = pd.to_datetime(stock_data['date'])
    if not emotion_data.empty:
        emotion_data['date'] = pd.to_datetime(emotion_data['date'])
    
    # Apply time filtering
    if time_range != "All":
        days_map = {"Last 1 Year": 365, "Last 6 Months": 180, "Last 3 Months": 90}
        cutoff_date = stock_data['date'].max() - timedelta(days=days_map[time_range])
        stock_data = stock_data[stock_data['date'] >= cutoff_date]
        
        if not emotion_data.empty:
            emotion_data = emotion_data[emotion_data['date'] >= cutoff_date]
    
    # Top metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        price_change = (stock_data['close'].iloc[-1] / stock_data['close'].iloc[0] - 1) * 100
        
        # Calculate annualized return for better context
        start_date = pd.to_datetime(stock_data['date'].iloc[0])
        end_date = pd.to_datetime(stock_data['date'].iloc[-1])
        years = (end_date - start_date).days / 365.25
        annualized_return = ((stock_data['close'].iloc[-1] / stock_data['close'].iloc[0]) ** (1/years) - 1) * 100
        
        st.metric(
            "Cumulative Return", 
            f"{price_change:.1f}%",
            delta=f"Annualized: {annualized_return:.1f}%"
        )
    
    with col2:
        volatility = stock_data['daily_return'].std() * np.sqrt(252) * 100
        st.metric("Annualized Volatility", f"{volatility:.1f}%")
    
    with col3:
        up_days = len(stock_data[stock_data['price_direction'] == 1])
        total_days = len(stock_data[stock_data['price_direction'].notna()])
        st.metric("Up Days Ratio", f"{up_days/total_days*100:.1f}%")
    
    with col4:
        if not emotion_data.empty:
            avg_news = emotion_data['news_count'].mean()
            st.metric("Avg Daily News", f"{avg_news:.0f}")
    
    # Main chart: Candlestick + Technical indicators
    st.markdown('<h2 class="sub-header">📊 Price Trends and Technical Indicators</h2>', unsafe_allow_html=True)
    
    # Create subplots
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=('Price and Technical Indicators', 'Volume', 'Emotion Intensity')
    )
    
    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=stock_data['date'],
        open=stock_data['open'],
        high=stock_data['high'], 
        low=stock_data['low'],
        close=stock_data['close'],
        name='Candlestick'
    ), row=1, col=1)
    
    # Moving averages
    if 'sma_5' in stock_data.columns and 'sma_20' in stock_data.columns:
        fig.add_trace(go.Scatter(
            x=stock_data['date'], y=stock_data['sma_5'],
            line=dict(color='orange', width=1),
            name='SMA5'
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=stock_data['date'], y=stock_data['sma_20'],
            line=dict(color='blue', width=1),
            name='SMA20'
        ), row=1, col=1)
    
    # Volume
    colors = ['red' if row['close'] >= row['open'] else 'green' 
              for idx, row in stock_data.iterrows()]
    
    fig.add_trace(go.Bar(
        x=stock_data['date'],
        y=stock_data['volume'],
        marker_color=colors,
        name='Volume',
        opacity=0.7
    ), row=2, col=1)
    
    # Emotion intensity (if data available)
    if not emotion_data.empty and 'emotion_intensity' in emotion_data.columns:
        
        # Add debug info in sidebar
        with st.sidebar:
            if st.checkbox("🔍 Debug Info - Page 2", key="debug_page2"):
                st.write(f"**Emotion Data Shape**: {emotion_data.shape}")
                if 'emotion_intensity' in emotion_data.columns:
                    st.write(f"**Emotion Intensity Range**: {emotion_data['emotion_intensity'].min():.6f} - {emotion_data['emotion_intensity'].max():.6f}")
                    st.write(f"**Non-zero Values**: {(emotion_data['emotion_intensity'] > 0.001).sum()} / {len(emotion_data)}")
        
        if 'emotion_intensity' in emotion_data.columns:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(emotion_data['date']),
                y=emotion_data['emotion_intensity'],
                line=dict(color='purple', width=2),
                name='Emotion Intensity'
            ), row=3, col=1)
    
    fig.update_layout(
        height=800,
        title=f"{selected_stock} Comprehensive Analysis Chart",
        xaxis_rangeslider_visible=False
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Price direction distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<h3 class="sub-header">📊 Price Direction Distribution</h3>', unsafe_allow_html=True)
        
        direction_counts = stock_data['price_direction'].value_counts()
        
        fig_pie = go.Figure(data=[go.Pie(
            labels=['Down', 'Up'],
            values=[direction_counts.get(0, 0), direction_counts.get(1, 0)],
            hole=0.4,
            marker_colors=['#e74c3c', '#2ecc71']
        )])
        
        fig_pie.update_layout(title="Next-day Price Direction Distribution", height=400)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        st.markdown('<h3 class="sub-header">📰 News Volume vs Price Relationship</h3>', unsafe_allow_html=True)
        
        if not emotion_data.empty:
            # Merge data for analysis
            merged_data = pd.merge(
                stock_data[['date', 'daily_return']],
                emotion_data[['date', 'news_count']],
                on='date', how='inner'
            )
            
            if not merged_data.empty:
                fig_scatter = px.scatter(
                    merged_data,
                    x='news_count',
                    y='daily_return',
                    title='News Count vs Daily Return',
                    labels={'news_count': 'News Count', 'daily_return': 'Daily Return'}
                )
                
                fig_scatter.add_hline(y=0, line_dash="dash", line_color="gray")
                st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("No emotion data available for correlation analysis")

# Page 3: Sentiment Analysis Review
def show_sentiment_analysis_page(selected_stock):
    """Display sentiment analysis review page"""
    st.markdown('<h1 class="main-header">📰 Sentiment Analysis Review</h1>', unsafe_allow_html=True)
    
    # Load data
    emotion_data = load_emotion_data()
    stock_emotion = load_emotion_data(selected_stock)
    
    if emotion_data.empty:
        st.error("Unable to load emotion data")
        return
    
    emotion_data['date'] = pd.to_datetime(emotion_data['date'])
    
    # Select stock for detailed analysis
    st.markdown(f'<h2 class="sub-header">🎯 {selected_stock} Emotion Analysis Details</h2>', unsafe_allow_html=True)
    
    if not stock_emotion.empty:
        stock_emotion['date'] = pd.to_datetime(stock_emotion['date'])
        
        # Note: emotion_intensity is now calculated in load_emotion_data function
        
        # 7-dimensional emotion radar chart
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Emotion Dimensions Radar Chart")
            
            # Calculate average emotion values
            emotion_cols = ['combined_anger_avg', 'combined_disgust_avg', 'combined_fear_avg',
                           'combined_joy_avg', 'combined_neutral_avg', 'combined_sadness_avg', 
                           'combined_surprise_avg']
            
            available_emotions = [col for col in emotion_cols if col in stock_emotion.columns]
            
            if available_emotions:
                emotion_values = [stock_emotion[col].mean() for col in available_emotions]
                emotion_labels = [col.replace('combined_', '').replace('_avg', '').title() 
                                for col in available_emotions]
                
                fig_radar = go.Figure()
                
                fig_radar.add_trace(go.Scatterpolar(
                    r=emotion_values,
                    theta=emotion_labels,
                    fill='toself',
                    name=selected_stock
                ))
                
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[0, max(emotion_values) * 1.1]
                        )),
                    title="Average Emotion Intensity Distribution",
                    height=400
                )
                
                st.plotly_chart(fig_radar, use_container_width=True)
            else:
                st.warning("Missing emotion dimension data")
        
        with col2:
            st.markdown("### 📈 Emotion Intensity Time Series")
            
            # Add debug info in sidebar
            with st.sidebar:
                if st.checkbox("🔍 Debug Info - Page 3", key="debug_page3"):
                    st.write(f"**Stock Emotion Data Shape**: {stock_emotion.shape}")
                    st.write(f"**Columns**: {list(stock_emotion.columns)}")
                    if 'emotion_intensity' in stock_emotion.columns:
                        st.write(f"**Emotion Intensity Range**: {stock_emotion['emotion_intensity'].min():.6f} - {stock_emotion['emotion_intensity'].max():.6f}")
                        st.write(f"**Values > 0.001**: {(stock_emotion['emotion_intensity'] > 0.001).sum()} / {len(stock_emotion)}")
                        st.write(f"**Sample Values**: {stock_emotion['emotion_intensity'].head(5).tolist()}")
            
            if not stock_emotion.empty and 'emotion_intensity' in stock_emotion.columns and len(stock_emotion) > 0:
                fig_line = go.Figure()
                
                # Filter out zero or very small values for better visualization
                display_data = stock_emotion[stock_emotion['emotion_intensity'] > 0.001].copy()
                
                if not display_data.empty:
                    fig_line.add_trace(go.Scatter(
                        x=display_data['date'],
                        y=display_data['emotion_intensity'],
                        mode='lines+markers',
                        name=f'{selected_stock} Emotion Intensity',
                        line=dict(color='purple'),
                        marker=dict(size=4)
                    ))
                    
                    # Add moving average
                    if len(display_data) >= 7:
                        display_data['emotion_ma7'] = display_data['emotion_intensity'].rolling(7, min_periods=1).mean()
                        
                        fig_line.add_trace(go.Scatter(
                            x=display_data['date'],
                            y=display_data['emotion_ma7'],
                            mode='lines',
                            name='7-day Moving Average',
                            line=dict(color='orange', dash='dash', width=2)
                        ))
                    
                    fig_line.update_layout(
                        title=f"{selected_stock} Emotion Intensity Over Time",
                        xaxis_title="Date",
                        yaxis_title="Emotion Intensity",
                        height=400,
                        hovermode='x unified'
                    )
                    
                    st.plotly_chart(fig_line, use_container_width=True, key=f"emotion_time_series_{selected_stock}")
                else:
                    st.info(f"No significant emotion intensity data for {selected_stock}")
            else:
                st.info(f"No emotion data available for {selected_stock}")
    
    # Market-wide sentiment analysis
    st.markdown('<h2 class="sub-header">🌐 Market-wide Sentiment Analysis</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Stock Emotion Comparison")
        
        # Calculate average emotion intensity by stock (already calculated in load_emotion_data)
        
        if 'emotion_intensity' in emotion_data.columns:
            stock_emotion_summary = emotion_data.groupby('stock_symbol').agg({
                'emotion_intensity': 'mean',
                'news_count': 'mean'
            }).reset_index()
            
            # Highlight the selected stock
            colors = ['red' if stock == selected_stock else 'lightblue' for stock in stock_emotion_summary['stock_symbol']]
            
            fig_bar = go.Figure(data=[
                go.Bar(
                    x=stock_emotion_summary['stock_symbol'],
                    y=stock_emotion_summary['emotion_intensity'],
                    marker_color=colors,
                    text=stock_emotion_summary['emotion_intensity'].round(3),
                    textposition='outside'
                )
            ])
            
            fig_bar.update_layout(
                title='Average Emotion Intensity by Stock',
                xaxis_title='Stock Symbol',
                yaxis_title='Average Emotion Intensity',
                height=400
            )
            
            st.plotly_chart(fig_bar, use_container_width=True, key=f"emotion_comparison_{selected_stock}")
    
    with col2:
        st.markdown("### 📰 News Count Distribution")
        
        news_summary = emotion_data.groupby('stock_symbol')['news_count'].sum().reset_index()
        
        # Highlight selected stock in pie chart
        colors = ['red' if stock == selected_stock else None for stock in news_summary['stock_symbol']]
        
        fig_pie = go.Figure(data=[
            go.Pie(
                labels=news_summary['stock_symbol'],
                values=news_summary['news_count'],
                marker_colors=colors,
                pull=[0.1 if stock == selected_stock else 0 for stock in news_summary['stock_symbol']]
            )
        ])
        
        fig_pie.update_layout(
            title='News Count Distribution by Stock',
            height=400
        )
        
        st.plotly_chart(fig_pie, use_container_width=True, key=f"news_distribution_{selected_stock}")
    
    # Emotion-Price Correlation Analysis
    st.markdown('<h2 class="sub-header">📊 Emotion-Price Correlation Analysis</h2>', unsafe_allow_html=True)
    
    # Load stock price data for correlation analysis
    stock_data = load_stock_data(selected_stock)
    
    if not stock_data.empty and not stock_emotion.empty:
        # Merge emotion and price data
        stock_data['date'] = pd.to_datetime(stock_data['date'])
        merged_data = pd.merge(
            stock_data[['date', 'daily_return', 'next_day_return', 'price_direction']],
            stock_emotion[['date', 'combined_fear_avg', 'combined_joy_avg', 'combined_anger_avg', 
                          'combined_sadness_avg', 'combined_surprise_avg', 'emotion_intensity']],
            on='date', how='inner'
        )
        
        if not merged_data.empty and len(merged_data) > 10:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 📈 Fear vs Daily Return Correlation")
                
                # Calculate correlation
                fear_corr = merged_data['combined_fear_avg'].corr(merged_data['daily_return'])
                
                # Create scatter plot
                fig_fear = px.scatter(
                    merged_data,
                    x='combined_fear_avg',
                    y='daily_return',
                    title=f'Fear Emotion vs Daily Return (r = {fear_corr:.3f})',
                    labels={'combined_fear_avg': 'Fear Emotion Score', 'daily_return': 'Daily Return'},
                    opacity=0.6
                )
                
                # Add trend line
                fig_fear.add_traces(px.scatter(merged_data, x='combined_fear_avg', y='daily_return', trendline="ols").data[1])
                fig_fear.add_hline(y=0, line_dash="dash", line_color="gray")
                
                # Color code based on statistical significance
                if abs(fear_corr) > 0.3:
                    fig_fear.update_layout(title_font_color="green")
                elif abs(fear_corr) > 0.2:
                    fig_fear.update_layout(title_font_color="orange") 
                else:
                    fig_fear.update_layout(title_font_color="red")
                
                st.plotly_chart(fig_fear, use_container_width=True)
            
            with col2:
                st.markdown("### 📈 Joy vs Daily Return Correlation")
                
                # Calculate correlation
                joy_corr = merged_data['combined_joy_avg'].corr(merged_data['daily_return'])
                
                # Create scatter plot
                fig_joy = px.scatter(
                    merged_data,
                    x='combined_joy_avg',
                    y='daily_return',
                    title=f'Joy Emotion vs Daily Return (r = {joy_corr:.3f})',
                    labels={'combined_joy_avg': 'Joy Emotion Score', 'daily_return': 'Daily Return'},
                    opacity=0.6,
                    color_discrete_sequence=['green']
                )
                
                # Add trend line
                fig_joy.add_traces(px.scatter(merged_data, x='combined_joy_avg', y='daily_return', trendline="ols").data[1])
                fig_joy.add_hline(y=0, line_dash="dash", line_color="gray")
                
                # Color code based on statistical significance
                if joy_corr > 0.2:
                    fig_joy.update_layout(title_font_color="green")
                elif joy_corr > 0.1:
                    fig_joy.update_layout(title_font_color="orange")
                else:
                    fig_joy.update_layout(title_font_color="red")
                
                st.plotly_chart(fig_joy, use_container_width=True)
            
            # Correlation summary table
            st.markdown("### 📊 Emotion-Price Correlation Summary")
            
            correlation_data = {
                'Emotion': ['Fear', 'Joy', 'Anger', 'Sadness', 'Surprise'],
                'Correlation with Daily Return': [
                    merged_data['combined_fear_avg'].corr(merged_data['daily_return']),
                    merged_data['combined_joy_avg'].corr(merged_data['daily_return']),
                    merged_data['combined_anger_avg'].corr(merged_data['daily_return']),
                    merged_data['combined_sadness_avg'].corr(merged_data['daily_return']),
                    merged_data['combined_surprise_avg'].corr(merged_data['daily_return'])
                ],
                'Direction': ['Negative (Expected)', 'Positive (Expected)', 'Negative (Expected)', 'Negative (Expected)', 'Mixed'],
                'Hypothesis Status': []
            }
            
            # Add hypothesis validation status
            for corr in correlation_data['Correlation with Daily Return']:
                if abs(corr) > 0.2:
                    correlation_data['Hypothesis Status'].append('✅ Supported')
                elif abs(corr) > 0.1:
                    correlation_data['Hypothesis Status'].append('🔶 Weak Support')
                else:
                    correlation_data['Hypothesis Status'].append('❌ Not Supported')
            
            correlation_df = pd.DataFrame(correlation_data)
            correlation_df['Correlation with Daily Return'] = correlation_df['Correlation with Daily Return'].round(3)
            
            st.dataframe(correlation_df, use_container_width=True)
            
            # Statistical significance info
            sample_size = len(merged_data)
            st.info(f"""
            **Statistical Context:**
            - Sample size: {sample_size} observations
            - Strong correlation: |r| > 0.3 (Green)
            - Moderate correlation: |r| > 0.2 (Orange)  
            - Weak correlation: |r| ≤ 0.2 (Red)
            - Expected: Fear/Anger/Sadness negatively correlated, Joy positively correlated
            """)
        else:
            st.warning(f"Insufficient data for correlation analysis (need >10 observations, got {len(merged_data)})")
    else:
        st.warning("Cannot load data for correlation analysis")
    
    # News sample display
    st.markdown('<h2 class="sub-header">📋 News Sample Display</h2>', unsafe_allow_html=True)
    
    try:
        sample_news = pd.read_csv('processed_data/streamlit_data/sample_news_with_emotions.csv')
        high_emotion = pd.read_csv('processed_data/streamlit_data/high_emotion_news_samples.csv')
        
        # Select display type
        display_type = st.selectbox(
            "Select Display Type",
            ["High Emotion Intensity News", "Random News Samples"]
        )
        
        display_data = high_emotion if display_type == "High Emotion Intensity News" else sample_news.sample(50)
        
        # Filter selected stock
        if selected_stock != "All":
            display_data = display_data[display_data['stock_symbol'] == selected_stock]
        
        if not display_data.empty:
            st.dataframe(
                display_data[['date', 'stock_symbol', 'article_title', 'dominant_emotion', 'emotion_intensity']].head(20),
                use_container_width=True
            )
        else:
            st.info("No qualifying news samples for this stock")
            
    except Exception as e:
        st.error(f"Unable to load news sample data: {str(e)}")

# Import other page functions
from streamlit_pages import (
    show_feature_engineering_page, 
    show_model_training_page, 
    show_model_performance_page, 
    show_case_studies_page
)

# Main function
def main():
    """Main function"""
    # Create sidebar and get selections
    page, selected_stock, time_range = create_sidebar()
    
    # Display corresponding page based on selection
    if page == "overview":
        show_overview_page()
    elif page == "data_explorer":
        show_data_explorer_page(selected_stock, time_range)
    elif page == "sentiment_analysis":
        show_sentiment_analysis_page(selected_stock)
    elif page == "feature_engineering":
        show_feature_engineering_page(selected_stock)
    elif page == "model_training":
        show_model_training_page(selected_stock)
    elif page == "model_performance":
        show_model_performance_page(selected_stock)
    elif page == "case_studies":
        show_case_studies_page()
    
    # Footer information
    st.markdown("---")
    st.markdown("🔬 **Advanced Financial Sentiment Analysis System** | Machine Learning-based Stock Price Prediction | DAMO611 Course Project")

# Run application
if __name__ == "__main__":
    main()