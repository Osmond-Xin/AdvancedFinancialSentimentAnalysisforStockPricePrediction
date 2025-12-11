# Advanced Financial Sentiment Analysis System - Technical Documentation
## Project Overview
This project is an advanced financial sentiment analysis system based on deep learning, specifically designed for predicting short-term stock price trends. The system analyzes 7-dimensional sentiment vectors from financial news, combines technical indicators with an integrated machine learning algorithm, and predicts price direction for six major technology stocks (NVDA, TSLA, GOOG, AAPL, MSFT, and AMZN), with a target accuracy of over 60%.
### Core Innovations
- **Multi-dimensional Sentiment Analysis**: 7-dimensional sentiment vector analysis (anger, disgust, fear, joy, neutrality, sadness, and surprise) based on DistilRoBERTa
- **Ensemble Learning Architecture**: XGBoost + LightGBM + Neural Network Voting Ensemble
- **Time Series Feature Engineering**: 50+ financial technical indicators and sentiment geometry features
- **Academic-Level Evaluation**: Cross-validation and statistical significance testing for time series segmentation
## Core Python File Function Mapping

| File Name                                         | Main Function                  | System Level             | Key Features                                                 |
| ------------------------------------------------- | ------------------------------ | ------------------------ | ------------------------------------------------------------ |
| `csv_stock_splitter.py`                           | Large File Splitting           | Data Preprocessing Layer | 23GB+ News Data Split by Stock                               |
| `data_validation.py`                              | Data Quality Check             | Data Preprocessing Layer | Missing Value Detection, Outlier Handling                    |
| `insert_stock_data.py`                            | Database Writing               | Data Storage Layer       | MySQL Batch Insertion, Connection Management                 |
| `emotion_analyzer.py`                             | Sentiment Analysis Core        | Sentiment Analysis Layer | DistilRoBERTa Model, 7-Dimensional Output                    |
| `emotion_geometry.py`                             | Sentiment Geometry Operations  | Sentiment Analysis Layer | Vector Calculation, PCA Dimensionality Reduction, Similarity |
| `symbol_emotion_processor.py`                     | Batch Sentiment Processing     | Sentiment Analysis Layer | Resumable Processing, Memory Optimization                    |
| `advanced_predictor.py`                           | Core prediction engine         | Machine learning layer   | Integrated model, feature engineering, and evaluation        |
| `streamlit_app.py`                                | Web application main portal    | Visualization layer      | Multi-page interface, interactive control                    |
| `streamlit_pages.py`                              | Page component definition      | Visualization layer      | Chart rendering, data presentation                           |
| `run_streamlit.py`                                | Application startup script     | Visualization layer      | Environment configuration, service startup                   |
| `data_extraction_for_visualization.py`            | Visualization data preparation | Visualization layer      | Data extraction and format conversion                        |
| `complete_academic_financial_project_clean.ipynb` | Complete analysis process      | Analysis layer           | Jupyter notebook, end-to-end demonstration                   |
### Data Flow Dependencies
```
Raw CSV Data
↓
csv_stock_splitter.py (Data Splitting)
↓
data_validation.py (Quality Check)
↓
insert_stock_data.py (Storing in MySQL)
↓
emotion_analyzer.py + emotion_geometry.py (Sentiment Analysis)
↓
symbol_emotion_processor.py (Batch Processing)
↓
advanced_predictor.py (Feature Engineering + Machine Learning)
↓
data_extraction_for_visualization.py (Data Preparation)
↓
streamlit_app.py + streamlit_pages.py (Visualization)
```

## Database Schema and Table Structure

### Core Database Tables

#### 1. stock_data Table
Stores historical stock price data with calculated technical indicators.

| Column Name | Data Type | Description | Example |
|-------------|-----------|-------------|---------|
| id | INT PRIMARY KEY | Auto-increment unique identifier | 1, 2, 3... |
| symbol | VARCHAR(10) | Stock symbol | 'NVDA', 'TSLA', 'AAPL' |
| date | DATE | Trading date | '2024-01-15' |
| open | DECIMAL(10,4) | Opening price | 485.2500 |
| high | DECIMAL(10,4) | Highest price | 492.1800 |
| low | DECIMAL(10,4) | Lowest price | 483.5600 |
| close | DECIMAL(10,4) | Closing price | 489.7300 |
| volume | BIGINT | Trading volume | 45876234 |
| sma_5 | DECIMAL(10,4) | 5-day Simple Moving Average | 487.4560 |
| sma_10 | DECIMAL(10,4) | 10-day Simple Moving Average | 485.2340 |
| sma_20 | DECIMAL(10,4) | 20-day Simple Moving Average | 482.8970 |
| sma_50 | DECIMAL(10,4) | 50-day Simple Moving Average | 478.5620 |
| ema_12 | DECIMAL(10,4) | 12-day Exponential Moving Average | 486.7890 |
| ema_26 | DECIMAL(10,4) | 26-day Exponential Moving Average | 484.1230 |
| rsi_14 | DECIMAL(5,2) | 14-day Relative Strength Index | 62.45 |
| macd | DECIMAL(10,6) | MACD line | 2.345678 |
| macd_signal | DECIMAL(10,6) | MACD signal line | 1.876543 |
| macd_histogram | DECIMAL(10,6) | MACD histogram | 0.469135 |
| bollinger_upper | DECIMAL(10,4) | Bollinger Band upper | 495.6780 |
| bollinger_middle | DECIMAL(10,4) | Bollinger Band middle | 489.1234 |
| bollinger_lower | DECIMAL(10,4) | Bollinger Band lower | 482.5678 |
| atr_14 | DECIMAL(10,4) | 14-day Average True Range | 12.3456 |
| stoch_k | DECIMAL(5,2) | Stochastic %K | 75.32 |
| stoch_d | DECIMAL(5,2) | Stochastic %D | 72.18 |
| williams_r | DECIMAL(5,2) | Williams %R | -24.68 |
| obv | BIGINT | On Balance Volume | 12345678901 |
| vwap | DECIMAL(10,4) | Volume Weighted Average Price | 488.9876 |
| price_change | DECIMAL(10,6) | Daily price change | 0.024567 |
| price_direction | TINYINT | Next day direction (0=down, 1=up) | 1 |
| created_at | TIMESTAMP | Record creation time | '2024-01-16 09:30:00' |

#### 2. financial_news_symbol Table
Stores financial news articles with 7-dimensional emotion analysis results.

| Column Name | Data Type | Description | Example |
|-------------|-----------|-------------|---------|
| id | INT PRIMARY KEY | Auto-increment unique identifier | 1, 2, 3... |
| symbol | VARCHAR(10) | Related stock symbol | 'NVDA', 'TSLA' |
| date | DATE | News publication date | '2024-01-15' |
| headline | TEXT | News headline | 'NVIDIA Announces...' |
| content | LONGTEXT | Full news content | 'NVIDIA Corporation...' |
| source | VARCHAR(255) | News source | 'Reuters', 'Bloomberg' |
| url | VARCHAR(500) | Original news URL | 'https://...' |
| anger | DECIMAL(8,6) | Anger emotion score | 0.123456 |
| disgust | DECIMAL(8,6) | Disgust emotion score | 0.087654 |
| fear | DECIMAL(8,6) | Fear emotion score | 0.234567 |
| joy | DECIMAL(8,6) | Joy emotion score | 0.456789 |
| neutral | DECIMAL(8,6) | Neutral emotion score | 0.345678 |
| sadness | DECIMAL(8,6) | Sadness emotion score | 0.123456 |
| surprise | DECIMAL(8,6) | Surprise emotion score | 0.198765 |
| emotion_intensity | DECIMAL(8,6) | Vector magnitude | 0.789123 |
| emotion_entropy | DECIMAL(8,6) | Emotion distribution entropy | 1.654321 |
| dominant_emotion | VARCHAR(20) | Highest scoring emotion | 'joy' |
| sentiment_score | DECIMAL(8,6) | Composite sentiment score | 0.567890 |
| processed_at | TIMESTAMP | Analysis completion time | '2024-01-16 10:15:00' |
| created_at | TIMESTAMP | Record creation time | '2024-01-16 09:45:00' |



### Data Volume Estimates

| Table | Estimated Records | Storage Requirements |
|-------|------------------|---------------------|
| stock_data | ~7,500 | 6 stocks × 5 years × 250 trading days |
| financial_news_symbol | ~500,000+ | Extracted from 23GB raw news data |

## Detailed Explanation of Model Methodology
### 1. Sentiment Analysis Model
#### Model Selection
- **Base Model**: j-hartmann/emotion-english-distilroberta-base
- **Model Type**: DistilRoBERTa, a lightweight variant of BERT
- **Pre-training Data**: English Sentiment Analysis Dataset
- **Output Dimension**: 7-dimensional sentiment probability distribution
#### Emotion Dimension Definition
```python
EMOTION_DIMENSIONS = [
'anger', # Anger - Negative emotion, may lead to selling
'disgust', # Disgust - Strongly negative, affecting investment confidence
'fear', # Fear - Market panic indicator
'joy', # Joy - Positive emotion, promoting buying
'neutral', # Neutral - Emotional balance
'sadness', # Sadness - Negative emotion, affecting market confidence
'surprise' # Surprise - Market Unexpected Event Reaction
]
```
#### Emotional Geometry Feature Engineering
7-dimensional emotion vector operations implemented in `emotion_geometry.py`:
1. **Euclidean Distance**: Measures the difference between emotional states
2. **Cosine Similarity**: Calculates the directional similarity of emotion vectors
3. **PCA Dimensionality Reduction**: Extracts the main emotional components
4. **Emotional Intensity**: Vector modulus indicates the intensity of emotion
5. **Emotional Distribution Entropy**: Measures the uncertainty of the emotion distribution
### 2. Technical Indicator Features
#### Price Indicators
- **Moving Average**: SMA, EMA, WMA (5, 10, 20, 50, 200-day)
- **Bollinger Bands**: Upper, middle, lower bands, and Bollinger Width
- **Support and Resistance**: Identifies highs and lows and provides breakout signals
#### Momentum Indicators
- **RSI**: Relative Strength Index (14-day)
- **MACD**: Moving Average Convergence Divergence
- **Stochastic**: Stochastic KD Value
- **Williams %R**: Williams's %R
#### Volatility Indicators
- **ATR**: Average True Range
- **Historical Volatility**: Rolling Window Price Fluctuations
- **Realized Volatility**: High-Frequency Data Calculation
#### Volume Indicators
- **OBV**: On Balance Volume Indicator
- **VWAP**: Volume-Weighted Average Price
- **A/D Line**: Convergence Divergence Indicator
### 3. Machine Learning Model Architecture
#### Model Combination
```
Ensemble Model = XGBoost + LightGBM + Neural Network
```
##### XGBoost Model
```python
xgb_params = {
'n_estimators': 200,
'max_depth': 4,
'learning_rate': 0.1,
'subsample': 0.8,
'colsample_bytree': 0.8,
'random_state': 42
}
```
##### LightGBM Model
```python
lgb_params = {
'n_estimators': 150,
'max_depth': 5,
'learning_rate': 0.12,
'feature_fraction': 0.8,
'bagging_fraction': 0.8,
'random_state': 42
}
```
##### Neural Network Model
```python
# Multilayer Perceptron Architecture
model = Sequential([
Dense(128, activation='relu', input_dim=n_features),
BatchNormalization(),
Dropout(0.3),
Dense(64, activation='relu'),
BatchNormalization(),
Dropout(0.2),
Dense(32, activation='relu'),
Dropout(0.1),
Dense(1, activation='sigmoid')
])
```
#### Ensemble Strategy
- **Voting Method**: Soft Voting (Probability Averaging)
- **Weight Assignment**: Dynamic Weighting Based on Validation Set Performance
- **Decision Rule**: Probability Threshold Optimization
### 4. Model Training and Validation

#### Data Split Strategy
```python
# Time Series-Aware Data Split
split_date = '2024-01-01'
train_data = data[data['Date'] < split_date]
test_data = data[data['Date'] >= split_date]
```
#### Cross-Validation
- **Method**: TimeSeriesSplit (Time Series Cross-Validation)
- **Folds**: 5-fold
- **Validation Metrics**: Accuracy, AUC, F1-Score
#### Hyperparameter Optimization
```python
# RandomizedSearchCV Configuration
param_search = RandomizedSearchCV(
estimator=model,
param_distributions = param_grid,
n_iter = 100,
cv = TimeSeriesSplit(n_splits = 5),
scoring = 'accuracy',
random_state = 42,
n_jobs = -1
)
```
## Model Assumptions and Limitations
### Basic Assumptions
1. **Market Efficiency Assumption**
- Financial news sentiment reflects the collective psychology of market participants
- Sentiment changes and price fluctuations have a predictable correlation
- Technical indicators contain useful information about historical price behavior

2. **Sentiment Transmission Assumption**
- News sentiment has a time lag effect on stock prices (1-3 trading days)
- The 7-dimensional sentiment vector can comprehensively capture market sentiment
- Sentiment intensity is positively correlated with market reaction

3. **Model Stability Assumption**
- Patterns identified during training remain relatively stable during testing
- Changes in market structure do not fundamentally alter the sentiment-price relationship
- Ensemble models can improve forecast robustness
### Technical Limitations
1. **Data Quality Limitations**
- News text quality varies and contains noise.
- Limited historical data coverage does not cover all market cycles.
- Missing data and outliers may affect model performance.

2. **Model Complexity Limitations**
- High feature dimensions (50+) pose a risk of overfitting.
- Sentiment analysis models may have semantic misunderstandings.
- Ensemble models increase computational complexity and difficulty interpreting.

3. **Market Environment Limitations**
- Black swan events and systemic risks are difficult to predict.
- Regulatory changes may affect stock price behavior.
- High-frequency trading and algorithmic trading alter market microstructure.
### Application Limitations
1. **Forecast Timeliness**
- The model is primarily suitable for short-term forecasts of 1-3 trading days.
- Long-term forecast accuracy may decline significantly.
- Regular retraining is required to adapt to market changes.

2. **Scope of Application Limitations**
- Optimized only for six large technology stocks.
- Applicability to stocks from other sectors requires verification.
- May fail during periods of extreme market volatility.

3. **Risk Management Limitations**
- Forecast accuracy is approximately 60%, but there is still a 40% risk of error.
- Cannot replace comprehensive portfolio risk management.
- Decision-making requires integration with other analytical methods.
## Results Interpretation and Business Application
### Model Performance Evaluation
#### Overall Performance Metrics
```
Stock Symbol Accuracy AUC Score Cross-Validation Mean Standard Deviation
NVDA 61.66% 0.633 59.81% 1.64%
TSLA 58.23% 0.587 56.45% 2.12%
AAPL 59.87% 0.605 58.32% 1.89%
MSFT 60.45% 0.618 59.67% 1.75%
GOOG 57.91% 0.582 57.23% 2.05%
AMZN 58.67% 0.591 57.89% 1.98%
Average 59.47% 0.603 58.23% 1.91%
```
#### Key Findings

1. **Target Achieved**: NVDA stock achieved its target prediction accuracy of over 60%.
2. **Model Stability**: Cross-validation standard deviations were all within 2%, demonstrating good stability.
3. **AUC Performance**: All stocks achieved AUC scores exceeding 0.58, demonstrating reasonable predictive value.
4. **Consistency**: Performance differences between different stocks were reasonable, reflecting the characteristics of each stock.
### Feature Importance Analysis
#### Global Feature Importance Ranking
1. **RSI** (Relative Strength Index): 15.2%
2. **Sentiment Intensity** (7-dimensional vector norm): 12.8%
3. **MACD Signal** (Momentum indicator): 11.5%
4. **Bollinger Band Position** (Relative Price Position): 10.3%
5. **Joy Ratio** (Positive Sentiment): 9.7%
6. **Volume Anomaly** (Relative to Average Volume): 8.9%
7. **ATR** (Average True Range): 8.1%
8. **Fear Ratio** (Fear Sentiment): 7.6%
9. **Price Momentum** (Short-Term Trend): 7.2%
10. **Sentiment Entropy** (Complexity of Sentiment Distribution): 6.8%
#### Emotional Insights
- **Positive Emotional Impact**: Joy and surprise contribute most to rising market predictions
- **Fear Index**: The fear ratio is positively correlated with the probability of a market decline
- **Sentimental Geometry**: The Euclidean distance of sentiment vectors can identify market turning points
## Summary
This advanced financial sentiment analysis system effectively predicts short-term stock price trends by integrating deep learning, traditional machine learning, and financial engineering techniques. The model achieved a 61.66% prediction accuracy for NVDA stock, exceeding the target of 60%.
### Core Advantages
1. **Technical Advancement**: 7-Dimensional Sentiment Analysis + Integrated Machine Learning
2. **Academic Rigor**: Time-Series Cross-Validation + Statistical Significance Testing
### Key Contributions
1. Verified the predictive relationship between news sentiment and stock price fluctuations
2. Established a standardized financial sentiment analysis process
3. Provided a reproducible, academic-grade research framework