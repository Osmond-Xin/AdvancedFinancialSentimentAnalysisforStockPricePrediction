# Advanced Financial Sentiment Analysis for Stock Price Prediction
# Class Definition Module

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
import json
from tqdm import tqdm
warnings.filterwarnings('ignore')

# Statistical Analysis Libraries
from scipy import stats
from scipy.stats import pearsonr, spearmanr, normaltest, ttest_ind, chi2_contingency
from statsmodels.stats.contingency_tables import mcnemar

# Database Connectivity
import mysql.connector
from dotenv import load_dotenv

# Advanced Machine Learning Libraries
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

# Machine Learning
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold,
    GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
)
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, RFE, VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# Deep Learning
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# Evaluation Metrics
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, accuracy_score,
    precision_score, recall_score, f1_score
)

# Technical Indicators Module
try:
    from technical_indicators_utils import add_technical_indicators_to_stock_data
    TECH_AVAILABLE = True
except ImportError:
    TECH_AVAILABLE = False

# Emotion Analysis Module
try:
    from emotion_geometry import EmotionVector
    EMOTION_VECTOR_AVAILABLE = True
except ImportError:
    EMOTION_VECTOR_AVAILABLE = False

# Set Random Seed for Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
if TF_AVAILABLE:
    tf.random.set_seed(RANDOM_STATE)


class AdvancedSentimentStockPredictor:
    """
    Advanced Sentiment-Based Stock Price Prediction System
    
    Combines emotion analysis, technical indicators and advanced ML algorithms
    for comprehensive stock price prediction with >60% accuracy target.
    """
    
    def __init__(self, stock_symbols=None, target_accuracy=0.6):
        """
        Initialize Advanced Predictor
        
        Args:
            stock_symbols: Target stock list (all 6 major stocks)
            target_accuracy: Target accuracy threshold
        """
        # Use all 6 major stocks from CLAUDE.md
        self.stock_symbols = stock_symbols or ['NVDA', 'TSLA', 'GOOG', 'AAPL', 'MSFT', 'AMZN']
        self.emotion_columns = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
        self.target_accuracy = target_accuracy
        
        # Database configuration
        self.db_config = {
            'host': os.getenv('DB_HOST', 'localhost'),
            'port': int(os.getenv('DB_PORT', 3306)),
            'database': os.getenv('DB_NAME'),
            'user': os.getenv('DB_USER'),
            'password': os.getenv('DB_PASSWORD'),
            'charset': 'utf8mb4',
            'autocommit': False
        }
        
        # Initialize components
        if EMOTION_VECTOR_AVAILABLE:
            self.emotion_vector = EmotionVector(normalize_input=True, scaler_type='standard')
        else:
            self.emotion_vector = None
            
        self.pca_analyzer = None
        self.feature_importance = {}
        
        # Results storage
        self.results = {}
        
        print(f"🚀 Advanced Stock Predictor Initialized")
        print(f"📈 Target Accuracy: {target_accuracy:.1%}")
        print(f"🎯 Target Stocks: {self.stock_symbols}")
        print(f"📊 Total Stocks: {len(self.stock_symbols)}")
    
    def connect_to_database(self):
        """Establish database connection"""
        try:
            connection = mysql.connector.connect(**self.db_config)
            return connection
        except Exception as e:
            print(f"Database connection failed: {e}")
            return None
    
    def load_enhanced_stock_data(self, symbol):
        """Load enhanced stock data from MySQL database with technical indicators"""
        connection = self.connect_to_database()
        if connection is None:
            print(f"❌ Database connection failed for {symbol}")
            return pd.DataFrame()
        
        try:
            print(f"📊 Loading {symbol} stock data from MySQL...")
            
            # Query stock data from MySQL
            query = """
            SELECT date, open, high, low, close, adj_close, volume
            FROM stock_data 
            WHERE symbol = %s
            ORDER BY date
            """
            
            df = pd.read_sql(query, connection, params=[symbol])
            
            if df.empty:
                print(f"No stock data found in database for: {symbol}")
                return pd.DataFrame()
            
            # Convert date column
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
            
            # Rename columns to match expected format
            df.columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
            
            # Add technical indicators if available
            if TECH_AVAILABLE:
                try:
                    # Since we can't use the file-based function, we'll add basic technical indicators here
                    df = self.add_basic_technical_indicators(df)
                except Exception as e:
                    print(f"Technical indicators calculation failed: {e}")
            else:
                # Add basic derived features
                df['daily_return'] = df['Close'].pct_change()
                df['next_day_return'] = df['daily_return'].shift(-1)
            
            if not df.empty:
                print(f"✅ Successfully loaded {symbol} stock data from MySQL: {len(df)} records")
                
                # Display technical indicators statistics
                technical_cols = [col for col in df.columns 
                                if any(indicator in col for indicator in 
                                       ['RSI', 'BB', 'MACD', 'SMA', 'EMA', 'ATR', 'Williams', 'Mom', 'ROC', 'Volume_'])]
                if technical_cols:
                    print(f"📈 Contains {len(technical_cols)} technical indicators")
                
            return df
            
        except Exception as e:
            print(f"Failed to load stock data from MySQL: {e}")
            return pd.DataFrame()
        finally:
            if connection.is_connected():
                connection.close()
    
    def add_basic_technical_indicators(self, df):
        """Add basic technical indicators when full tech module not available"""
        try:
            # Simple Moving Averages
            df['SMA_5'] = df['Close'].rolling(window=5).mean()
            df['SMA_20'] = df['Close'].rolling(window=20).mean()
            
            # Exponential Moving Averages
            df['EMA_12'] = df['Close'].ewm(span=12).mean()
            df['EMA_26'] = df['Close'].ewm(span=26).mean()
            
            # MACD
            df['MACD'] = df['EMA_12'] - df['EMA_26']
            df['MACD_signal'] = df['MACD'].ewm(span=9).mean()
            
            # RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['RSI_14'] = 100 - (100 / (1 + rs))
            
            # Bollinger Bands
            df['BB_middle'] = df['Close'].rolling(window=20).mean()
            bb_std = df['Close'].rolling(window=20).std()
            df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
            df['BB_lower'] = df['BB_middle'] - (bb_std * 2)
            
            # Volume indicators
            df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
            
            # Price-based indicators
            df['daily_return'] = df['Close'].pct_change()
            df['next_day_return'] = df['daily_return'].shift(-1)
            
            return df
        except Exception as e:
            print(f"Basic technical indicators calculation failed: {e}")
            # Add minimal required columns
            df['daily_return'] = df['Close'].pct_change()
            df['next_day_return'] = df['daily_return'].shift(-1)
            return df
    
    def load_enhanced_news_data(self, symbol, start_date=None, end_date=None):
        """Load enhanced news data from database"""
        connection = self.connect_to_database()
        if connection is None:
            return pd.DataFrame()
        
        try:
            base_query = """
            SELECT date, stock_symbol, article_title,
                   title_anger, title_disgust, title_fear, title_joy, 
                   title_neutral, title_sadness, title_surprise,
                   content_anger, content_disgust, content_fear, content_joy,
                   content_neutral, content_sadness, content_surprise
            FROM financial_news_symbol 
            WHERE stock_symbol = %s AND emotion_analyzed = TRUE
            """
            
            params = [symbol]
            
            if start_date:
                base_query += " AND date >= %s"
                params.append(start_date)
                
            if end_date:
                base_query += " AND date <= %s" 
                params.append(end_date)
                
            base_query += " ORDER BY date"
            
            df = pd.read_sql(base_query, connection, params=params)
            df['date'] = pd.to_datetime(df['date'])
            
            print(f"📰 Successfully loaded {symbol} news data: {len(df)} records")
            return df
            
        except Exception as e:
            print(f"Failed to query news data: {e}")
            return pd.DataFrame()
        finally:
            if connection.is_connected():
                connection.close()
    
    def calculate_emotion_intensity(self, emotion_values):
        """Calculate emotion intensity (compatible version)"""
        if self.emotion_vector:
            return self.emotion_vector.emotion_intensity(emotion_values)
        else:
            # Simplified version: use Euclidean distance
            return np.sqrt(np.sum(emotion_values ** 2))
    
    def calculate_emotion_diversity(self, emotion_values):
        """Calculate emotion diversity (compatible version)"""
        if self.emotion_vector:
            return self.emotion_vector.emotion_diversity(emotion_values)
        else:
            # Simplified version: use standard deviation
            return np.std(emotion_values) if len(emotion_values) > 1 else 0
    
    def get_dominant_emotion(self, emotion_values):
        """Get dominant emotion (compatible version)"""
        if self.emotion_vector:
            return self.emotion_vector.dominant_emotion(emotion_values)
        else:
            # Simplified version: return index of maximum value
            max_idx = np.argmax(emotion_values)
            return self.emotion_columns[max_idx] if max_idx < len(self.emotion_columns) else 'neutral'
    
    def create_advanced_emotion_features(self, news_df):
        """
        Create advanced emotion features
        
        Args:
            news_df: News data
        
        Returns:
            pd.DataFrame: Daily data with advanced emotion features
        """
        if news_df.empty:
            return pd.DataFrame()
        
        print(f"🔧 Creating advanced emotion features...")
        
        # Aggregate basic emotion data by date
        emotion_cols = {}
        for emotion in self.emotion_columns:
            emotion_cols[f'title_{emotion}'] = ['mean', 'std', 'max', 'min']
            emotion_cols[f'content_{emotion}'] = ['mean', 'std', 'max', 'min']
        
        emotion_cols['article_title'] = 'count'
        
        try:
            daily_agg = news_df.groupby(news_df['date'].dt.date).agg({
                'stock_symbol': 'first',
                **emotion_cols
            }).reset_index()
            
            # Flatten multi-level column names
            daily_agg.columns = ['_'.join(col).strip() if isinstance(col, tuple) and col[1] else col[0] if isinstance(col, tuple) else col 
                               for col in daily_agg.columns.values]
            daily_agg.rename(columns={'date_': 'date', 'article_title_count': 'news_count'}, inplace=True)
            daily_agg['date'] = pd.to_datetime(daily_agg['date'])
            
            # Handle NaN values
            numeric_columns = daily_agg.select_dtypes(include=[np.number]).columns
            daily_agg[numeric_columns] = daily_agg[numeric_columns].fillna(0)
            
            # Calculate advanced emotion features
            for prefix in ['title', 'content']:
                # Basic emotion vector (using mean values)
                emotion_means = [f'{prefix}_{emotion}_mean' for emotion in self.emotion_columns]
                available_means = [col for col in emotion_means if col in daily_agg.columns]
                
                if available_means:
                    emotion_values = daily_agg[available_means].values
                    
                    # Emotion intensity and diversity
                    intensities = []
                    diversities = []
                    dominant_emotions = []
                    
                    for vec in emotion_values:
                        intensities.append(self.calculate_emotion_intensity(vec))
                        diversities.append(self.calculate_emotion_diversity(vec))
                        dominant_emotions.append(self.get_dominant_emotion(vec))
                    
                    daily_agg[f'{prefix}_emotion_intensity'] = intensities
                    daily_agg[f'{prefix}_emotion_diversity'] = diversities
                    daily_agg[f'{prefix}_dominant_emotion'] = dominant_emotions
                    
                    # Emotion volatility (using std values)
                    emotion_stds = [f'{prefix}_{emotion}_std' for emotion in self.emotion_columns]
                    available_stds = [col for col in emotion_stds if col in daily_agg.columns]
                    
                    if available_stds:
                        std_values = daily_agg[available_stds].fillna(0).values
                        daily_agg[f'{prefix}_emotion_volatility'] = np.mean(std_values, axis=1)
                    
                    # Emotion range features (max - min)
                    for emotion in self.emotion_columns:
                        max_col = f'{prefix}_{emotion}_max'
                        min_col = f'{prefix}_{emotion}_min'
                        
                        if max_col in daily_agg.columns and min_col in daily_agg.columns:
                            daily_agg[f'{prefix}_{emotion}_range'] = daily_agg[max_col] - daily_agg[min_col]
            
            # Create title and content combination features
            for emotion in self.emotion_columns:
                title_col = f'title_{emotion}_mean'
                content_col = f'content_{emotion}_mean'
                
                if title_col in daily_agg.columns and content_col in daily_agg.columns:
                    # Combined mean
                    daily_agg[f'combined_{emotion}_mean'] = (daily_agg[title_col] + daily_agg[content_col]) / 2
                    
                    # Title-content difference
                    daily_agg[f'{emotion}_title_content_diff'] = daily_agg[title_col] - daily_agg[content_col]
            
            # Time rolling features (past 3-day moving average)
            daily_agg = daily_agg.sort_values('date')
            
            for emotion in self.emotion_columns:
                combined_col = f'combined_{emotion}_mean'
                if combined_col in daily_agg.columns:
                    daily_agg[f'{emotion}_3day_ma'] = daily_agg[combined_col].rolling(window=3, min_periods=1).mean()
                    daily_agg[f'{emotion}_3day_trend'] = daily_agg[combined_col] - daily_agg[f'{emotion}_3day_ma']
            
            # News volume features
            if 'news_count' in daily_agg.columns:
                daily_agg['news_count_3day_ma'] = daily_agg['news_count'].rolling(window=3, min_periods=1).mean()
                daily_agg['news_volume_spike'] = (daily_agg['news_count'] / daily_agg['news_count_3day_ma'].where(daily_agg['news_count_3day_ma'] != 0, 1) - 1)
            
            print(f"✅ Advanced emotion feature creation completed, total {len(daily_agg.columns)} features")
            return daily_agg
            
        except Exception as e:
            print(f"Advanced emotion feature creation failed: {e}")
            # Return basic aggregation
            try:
                basic_agg = news_df.groupby(news_df['date'].dt.date).agg({
                    'stock_symbol': 'first',
                    'article_title': 'count'
                }).reset_index()
                basic_agg.columns = ['date', 'stock_symbol', 'news_count']
                basic_agg['date'] = pd.to_datetime(basic_agg['date'])
                return basic_agg
            except:
                return pd.DataFrame()
    
    def create_enhanced_features(self, merged_df):
        """
        Create enhanced feature engineering to improve accuracy
        
        Args:
            merged_df: Merged data
        
        Returns:
            pd.DataFrame: Data with enhanced features
        """
        print(f"🔧 Executing advanced feature engineering...")
        
        df = merged_df.copy()
        
        # 1. Price-related features
        if 'Close' in df.columns:
            # Price momentum features
            df['price_momentum_5'] = df['Close'].pct_change(5)
            df['price_momentum_10'] = df['Close'].pct_change(10)
            df['price_acceleration'] = df['Close'].pct_change(5) - df['Close'].pct_change(10)
            
            # Price volatility
            df['price_volatility_5'] = df['Close'].pct_change().rolling(5).std()
            df['price_volatility_10'] = df['Close'].pct_change().rolling(10).std()
            
            # Relative price position
            df['price_position_20'] = (df['Close'] - df['Close'].rolling(20).min()) / (df['Close'].rolling(20).max() - df['Close'].rolling(20).min())
            
        # 2. Volume feature enhancement
        if 'Volume' in df.columns:
            # Volume ratios
            df['volume_ratio_5'] = df['Volume'] / df['Volume'].rolling(5).mean()
            df['volume_ratio_10'] = df['Volume'] / df['Volume'].rolling(10).mean()
            
            # Price-volume relationship
            if 'Close' in df.columns:
                df['price_volume_trend'] = df['Close'].pct_change() * df['volume_ratio_5']
                df['volume_price_disparity'] = (df['Volume'].pct_change() - df['Close'].pct_change()).abs()
        
        # 3. Technical indicator combination features
        technical_indicators = ['RSI_14', 'BB_upper', 'BB_middle', 'BB_lower', 'MACD', 'MACD_signal']
        
        for indicator in technical_indicators:
            if indicator in df.columns:
                # Normalized technical indicators
                df[f'{indicator}_normalized'] = (df[indicator] - df[indicator].rolling(20).mean()) / df[indicator].rolling(20).std()
                
                # Technical indicator momentum
                df[f'{indicator}_momentum'] = df[indicator] - df[indicator].shift(1)
        
        # 4. Emotion feature enhancement
        emotion_cols = [col for col in df.columns if any(emotion in col.lower() for emotion in self.emotion_columns)]
        
        if emotion_cols:
            # Emotion change features
            for col in emotion_cols:
                if col.endswith('_mean'):
                    # Emotion change rate
                    df[f'{col}_change'] = df[col] - df[col].shift(1)
                    # Emotion trend
                    df[f'{col}_trend_3'] = df[col].rolling(3).apply(lambda x: 1 if x.iloc[-1] > x.iloc[0] else 0)
            
            # Cross-emotion features
            positive_emotions = [col for col in emotion_cols if 'joy' in col.lower()]
            negative_emotions = [col for col in emotion_cols if any(neg in col.lower() for neg in ['anger', 'fear', 'sadness'])]
            
            if positive_emotions and negative_emotions:
                # Positive-negative emotion ratio
                df['pos_neg_emotion_ratio'] = df[positive_emotions].mean(axis=1) / (df[negative_emotions].mean(axis=1) + 1e-6)
                
                # Emotion net sentiment
                df['emotion_net_sentiment'] = df[positive_emotions].mean(axis=1) - df[negative_emotions].mean(axis=1)
        
        # 5. Time features
        if 'date' in df.columns:
            df['weekday'] = pd.to_datetime(df['date']).dt.weekday
            df['month'] = pd.to_datetime(df['date']).dt.month
            df['quarter'] = pd.to_datetime(df['date']).dt.quarter
            
            # Market effect features
            df['is_monday'] = (df['weekday'] == 0).astype(int)
            df['is_friday'] = (df['weekday'] == 4).astype(int)
            df['is_month_end'] = pd.to_datetime(df['date']).dt.is_month_end.astype(int)
        
        # 6. Feature interactions
        # RSI and emotion intensity interaction
        if 'RSI_14' in df.columns and 'title_emotion_intensity' in df.columns:
            df['rsi_sentiment_interaction'] = df['RSI_14'] * df['title_emotion_intensity']
        
        # Volume and news count interaction
        if 'Volume' in df.columns and 'news_count' in df.columns:
            df['volume_news_interaction'] = df['Volume'].pct_change() * df['news_count']
        
        # Handle infinite values and NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(method='ffill').fillna(0)
        
        print(f"✅ Advanced feature engineering completed, total features: {len(df.columns)}")
        return df
    
    def advanced_feature_selection(self, X, y, n_features=50):
        """
        Advanced feature selection
        
        Args:
            X: Feature data
            y: Target variable
            n_features: Number of features to select
        
        Returns:
            tuple: (selected features, selector object)
        """
        print(f"🔍 Executing advanced feature selection (selecting {n_features} from {X.shape[1]} features)...")
        
        try:
            # 1. Variance-based feature selection (remove low variance features)
            variance_selector = VarianceThreshold(threshold=0.01)
            X_variance = variance_selector.fit_transform(X)
            variance_features = X.columns[variance_selector.get_support()]
            
            print(f"  After variance filtering: {len(variance_features)} features retained")
            
            # 2. Univariate feature selection
            selector = SelectKBest(score_func=f_classif, k=min(n_features, len(variance_features)))
            X_selected = selector.fit_transform(X[variance_features], y)
            selected_features = variance_features[selector.get_support()]
            
            # 3. Feature importance scoring
            feature_scores = selector.scores_[selector.get_support()]
            feature_importance = dict(zip(selected_features, feature_scores))
            
            print(f"  Final selection: {len(selected_features)} features")
            print(f"  Top 5 features: {sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]}")
            
            return selected_features, selector
            
        except Exception as e:
            print(f"  Feature selection failed: {e}")
            # Return first n_features of original features
            return X.columns[:min(n_features, len(X.columns))], None
    
    def build_advanced_models(self, X_train, X_test, y_train, y_test, use_hyperopt=True):
        """
        Build advanced machine learning models
        
        Args:
            X_train, X_test, y_train, y_test: Training and testing data
            use_hyperopt: Whether to use hyperparameter optimization
        
        Returns:
            dict: Model results
        """
        advanced_results = {}
        
        print(f"🤖 Starting advanced model training (features: {X_train.shape[1]}, samples: {len(X_train)})")
        
        # 1. XGBoost Model
        if XGB_AVAILABLE:
            try:
                print("🚀 Training XGBoost model...")
                xgb_results = self.train_xgboost_model(X_train, X_test, y_train, y_test, use_hyperopt)
                if xgb_results:
                    advanced_results['XGBoost'] = xgb_results
            except Exception as e:
                print(f"❌ XGBoost training failed: {e}")
        
        # 2. LightGBM Model
        if LGB_AVAILABLE:
            try:
                print("🚀 Training LightGBM model...")
                lgb_results = self.train_lightgbm_model(X_train, X_test, y_train, y_test, use_hyperopt)
                if lgb_results:
                    advanced_results['LightGBM'] = lgb_results
            except Exception as e:
                print(f"❌ LightGBM training failed: {e}")
        
        # 3. sklearn Neural Network
        try:
            print("🚀 Training sklearn neural network...")
            sklearn_nn_results = self.train_sklearn_neural_network(X_train, X_test, y_train, y_test, use_hyperopt)
            if sklearn_nn_results:
                advanced_results['Sklearn_NN'] = sklearn_nn_results
        except Exception as e:
            print(f"❌ sklearn neural network training failed: {e}")
        
        # 4. Deep Neural Network (if TensorFlow available)
        if TF_AVAILABLE:
            try:
                print("🚀 Training deep neural network...")
                nn_results = self.train_tensorflow_neural_network(X_train, X_test, y_train, y_test)
                if nn_results:
                    advanced_results['TensorFlow_NN'] = nn_results
            except Exception as e:
                print(f"❌ TensorFlow neural network training failed: {e}")
        
        print(f"✅ Training completed, successful models: {len(advanced_results)}")
        return advanced_results
    
    def train_xgboost_model(self, X_train, X_test, y_train, y_test, use_hyperopt=True):
        """Train XGBoost model"""
        try:
            if use_hyperopt and len(X_train) > 100:
                # Simplified parameter search space
                param_grid = {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 4, 5, 6],
                    'learning_rate': [0.05, 0.1, 0.15, 0.2]
                }
                
                xgb_model = xgb.XGBClassifier(
                    random_state=RANDOM_STATE, 
                    eval_metric='logloss',
                    verbosity=0
                )
                
                random_search = RandomizedSearchCV(
                    xgb_model, param_grid, n_iter=8,
                    cv=5, scoring='accuracy', n_jobs=-1, random_state=RANDOM_STATE
                )
                
                random_search.fit(X_train, y_train)
                best_xgb = random_search.best_estimator_
                best_params = random_search.best_params_
                
                print(f"  XGBoost best parameters: {best_params}")
            else:
                # Use default parameters
                best_xgb = xgb.XGBClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.1,
                    random_state=RANDOM_STATE, eval_metric='logloss', verbosity=0
                )
                best_xgb.fit(X_train, y_train)
                best_params = best_xgb.get_params()
            
            # Prediction and evaluation
            y_pred = best_xgb.predict(X_test)
            y_pred_proba = best_xgb.predict_proba(X_test)[:, 1]
            
            # Feature importance
            feature_importance = dict(zip(X_train.columns, best_xgb.feature_importances_))
            
            # Cross validation
            cv_scores = cross_val_score(best_xgb, X_train, y_train, cv=5, scoring='accuracy')
            
            accuracy = accuracy_score(y_test, y_pred)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            print(f"  XGBoost - Accuracy: {accuracy:.3f}, AUC: {auc_score:.3f}")
            
            return {
                'model': best_xgb,
                'best_params': best_params,
                'accuracy': accuracy,
                'auc_score': auc_score,
                'cv_scores': cv_scores,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'feature_importance': feature_importance,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
        except Exception as e:
            print(f"  XGBoost training failed: {e}")
            return {}
    
    def train_lightgbm_model(self, X_train, X_test, y_train, y_test, use_hyperopt=True):
        """Train LightGBM model"""
        try:
            if use_hyperopt and len(X_train) > 100:
                param_grid = {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 4, 5, 6],
                    'learning_rate': [0.05, 0.1, 0.15, 0.2],
                    'num_leaves': [10, 20, 31, 50]
                }
                
                lgb_model = lgb.LGBMClassifier(
                    random_state=RANDOM_STATE, 
                    verbose=-1,
                    force_row_wise=True
                )
                
                random_search = RandomizedSearchCV(
                    lgb_model, param_grid, n_iter=8,
                    cv=5, scoring='accuracy', n_jobs=-1, random_state=RANDOM_STATE
                )
                
                random_search.fit(X_train, y_train)
                best_lgb = random_search.best_estimator_
                best_params = random_search.best_params_
                
                print(f"  LightGBM best parameters: {best_params}")
            else:
                best_lgb = lgb.LGBMClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.1,
                    random_state=RANDOM_STATE, verbose=-1, force_row_wise=True
                )
                best_lgb.fit(X_train, y_train)
                best_params = best_lgb.get_params()
            
            # Prediction and evaluation
            y_pred = best_lgb.predict(X_test)
            y_pred_proba = best_lgb.predict_proba(X_test)[:, 1]
            
            # Feature importance
            feature_importance = dict(zip(X_train.columns, best_lgb.feature_importances_))
            
            # Cross validation
            cv_scores = cross_val_score(best_lgb, X_train, y_train, cv=5, scoring='accuracy')
            
            accuracy = accuracy_score(y_test, y_pred)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            print(f"  LightGBM - Accuracy: {accuracy:.3f}, AUC: {auc_score:.3f}")
            
            return {
                'model': best_lgb,
                'best_params': best_params,
                'accuracy': accuracy,
                'auc_score': auc_score,
                'cv_scores': cv_scores,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'feature_importance': feature_importance,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
        except Exception as e:
            print(f"  LightGBM training failed: {e}")
            return {}
    
    def train_sklearn_neural_network(self, X_train, X_test, y_train, y_test, use_hyperopt=True):
        """Train sklearn neural network"""
        try:
            # Data standardization
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            if use_hyperopt and len(X_train) > 100:
                param_grid = {
                    'hidden_layer_sizes': [(50,), (100,), (100, 50), (150, 75)],
                    'activation': ['relu', 'tanh'],
                    'alpha': [0.0001, 0.001, 0.01]
                }
                
                mlp = MLPClassifier(random_state=RANDOM_STATE, max_iter=500)
                
                random_search = RandomizedSearchCV(
                    mlp, param_grid, n_iter=8,
                    cv=5, scoring='accuracy', n_jobs=-1, random_state=RANDOM_STATE
                )
                
                random_search.fit(X_train_scaled, y_train)
                best_mlp = random_search.best_estimator_
                best_params = random_search.best_params_
                
                print(f"  sklearn neural network best parameters: {best_params}")
            else:
                best_mlp = MLPClassifier(
                    hidden_layer_sizes=(100, 50),
                    activation='relu',
                    alpha=0.001,
                    random_state=RANDOM_STATE,
                    max_iter=500
                )
                best_mlp.fit(X_train_scaled, y_train)
                best_params = best_mlp.get_params()
            
            # Prediction and evaluation
            y_pred = best_mlp.predict(X_test_scaled)
            y_pred_proba = best_mlp.predict_proba(X_test_scaled)[:, 1]
            
            # Cross validation
            cv_scores = cross_val_score(best_mlp, X_train_scaled, y_train, cv=5, scoring='accuracy')
            
            accuracy = accuracy_score(y_test, y_pred)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            print(f"  sklearn neural network - Accuracy: {accuracy:.3f}, AUC: {auc_score:.3f}")
            
            return {
                'model': best_mlp,
                'scaler': scaler,
                'best_params': best_params,
                'accuracy': accuracy,
                'auc_score': auc_score,
                'cv_scores': cv_scores,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
        except Exception as e:
            print(f"  sklearn neural network training failed: {e}")
            return {}
    
    def train_tensorflow_neural_network(self, X_train, X_test, y_train, y_test):
        """Train TensorFlow neural network (if available)"""
        if not TF_AVAILABLE:
            return {}
        
        try:
            # Data standardization
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Build neural network model
            model = Sequential([
                Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
                Dropout(0.3),
                Dense(64, activation='relu'),
                Dropout(0.2),
                Dense(32, activation='relu'),
                Dropout(0.1),
                Dense(1, activation='sigmoid')
            ])
            
            # Compile model
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            # Train model
            early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001)
            
            history = model.fit(
                X_train_scaled, y_train,
                validation_split=0.2,
                epochs=100,
                batch_size=32,
                callbacks=[early_stopping, reduce_lr],
                verbose=0
            )
            
            # Prediction
            y_pred_proba = model.predict(X_test_scaled, verbose=0).flatten()
            y_pred = (y_pred_proba > 0.5).astype(int)
            
            accuracy = accuracy_score(y_test, y_pred)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            print(f"  TensorFlow neural network - Accuracy: {accuracy:.3f}, AUC: {auc_score:.3f}")
            
            return {
                'model': model,
                'scaler': scaler,
                'history': history,
                'accuracy': accuracy,
                'auc_score': auc_score,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
        except Exception as e:
            print(f"  TensorFlow neural network training failed: {e}")
            return {}
    
    def build_ensemble_model(self, X_train, X_test, y_train, y_test):
        """
        Build ensemble model
        
        Args:
            X_train, X_test, y_train, y_test: Training and testing data
        
        Returns:
            dict: Ensemble model results
        """
        print(f"🎯 Building advanced ensemble model...")
        
        try:
            # Base models
            base_models = []
            
            # XGBoost
            if XGB_AVAILABLE:
                xgb_model = xgb.XGBClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.1,
                    random_state=RANDOM_STATE, eval_metric='logloss', verbosity=0
                )
                base_models.append(('xgb', xgb_model))
            
            # LightGBM
            if LGB_AVAILABLE:
                lgb_model = lgb.LGBMClassifier(
                    n_estimators=200, max_depth=4, learning_rate=0.1,
                    random_state=RANDOM_STATE, verbose=-1, force_row_wise=True
                )
                base_models.append(('lgb', lgb_model))
            
            # Random Forest
            rf_model = RandomForestClassifier(
                n_estimators=200, max_depth=6, 
                random_state=RANDOM_STATE, n_jobs=-1
            )
            base_models.append(('rf', rf_model))
            
            # Logistic Regression
            lr_model = LogisticRegression(
                random_state=RANDOM_STATE, max_iter=1000
            )
            base_models.append(('lr', lr_model))
            
            # Data standardization (for logistic regression)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Voting classifier
            voting_clf = VotingClassifier(
                estimators=base_models,
                voting='soft'  # Use probability voting
            )
            
            # Train voting classifier
            voting_clf.fit(X_train_scaled, y_train)
            
            # Prediction
            y_pred = voting_clf.predict(X_test_scaled)
            y_pred_proba = voting_clf.predict_proba(X_test_scaled)[:, 1]
            
            # Evaluation
            accuracy = accuracy_score(y_test, y_pred)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            # Cross validation
            cv_scores = cross_val_score(voting_clf, X_train_scaled, y_train, cv=5, scoring='accuracy')
            
            print(f"  Ensemble model - Accuracy: {accuracy:.3f}, AUC: {auc_score:.3f}")
            print(f"  Cross validation mean: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
            
            return {
                'model': voting_clf,
                'scaler': scaler,
                'accuracy': accuracy,
                'auc_score': auc_score,
                'cv_scores': cv_scores,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
        except Exception as e:
            print(f"  Ensemble model training failed: {e}")
            return {}
    
    def enhanced_analysis(self, symbol, target_accuracy=None):
        """
        Execute enhanced analysis targeting >60% accuracy
        
        Args:
            symbol: Stock symbol
            target_accuracy: Target accuracy threshold
        
        Returns:
            dict: Analysis results
        """
        if target_accuracy is None:
            target_accuracy = self.target_accuracy
        
        print(f"\n{'='*80}")
        print(f"🚀 Starting Enhanced Analysis for {symbol}")
        print(f"🎯 Target Accuracy: {target_accuracy:.1%}")
        print(f"{'='*80}")
        
        # 1. Data preparation and feature engineering
        print(f"\n📊 Step 1: Data Preparation and Feature Engineering...")
        news_df = self.load_enhanced_news_data(symbol)
        stock_df = self.load_enhanced_stock_data(symbol)
        
        if news_df.empty or stock_df.empty:
            print(f"❌ Data loading failed: {symbol}")
            return {}
        
        # Create basic emotion features
        daily_emotions = self.create_advanced_emotion_features(news_df)
        if daily_emotions.empty:
            return {}
        
        # Merge data
        price_df = stock_df.copy()
        if 'Date' in price_df.columns:
            price_df.rename(columns={'Date': 'date'}, inplace=True)
        
        merged_df = daily_emotions.merge(price_df, on='date', how='inner')
        
        if 'next_day_return' not in merged_df.columns:
            print(f"❌ Missing next_day_return column")
            return {}
        
        merged_df['price_direction'] = (merged_df['next_day_return'] > 0).astype(int)
        merged_df = merged_df.dropna(subset=['next_day_return'])
        
        if len(merged_df) < 50:
            print(f"❌ Insufficient data: {symbol} ({len(merged_df)} records)")
            return {}
        
        # Execute enhanced feature engineering
        enhanced_df = self.create_enhanced_features(merged_df)
        print(f"✅ Data preparation completed, samples: {len(enhanced_df)}")
        
        # 2. Feature selection and preparation
        print(f"\n📊 Step 2: Feature Selection and Data Preparation...")
        
        # Prepare features and labels
        numeric_features = enhanced_df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_patterns = ['price_direction', 'next_day_return', 'daily_return']
        all_features = [col for col in numeric_features 
                       if not any(pattern in col.lower() for pattern in exclude_patterns)]
        
        if len(all_features) < 10:
            print(f"❌ Too few available features: {len(all_features)}")
            return {}
        
        X = enhanced_df[all_features].fillna(0)
        y = enhanced_df['price_direction']
        
        # Check class balance
        class_counts = y.value_counts()
        print(f"  Class distribution: Down({class_counts.get(0, 0)}) vs Up({class_counts.get(1, 0)})")
        
        # Execute advanced feature selection
        selected_features, feature_selector = self.advanced_feature_selection(X, y, n_features=40)
        X_selected = X[selected_features]
        
        # 3. Time series splitting
        print(f"\n📊 Step 3: Time Series Splitting...")
        split_idx = int(len(X_selected) * 0.75)  # Increase training set proportion
        X_train, X_test = X_selected.iloc[:split_idx], X_selected.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        print(f"  Training set: {len(X_train)}, Test set: {len(X_test)}")
        
        if len(X_test) < 10:
            print(f"❌ Test set too small")
            return {}
        
        # 4. Model training and optimization
        print(f"\n📊 Step 4: Model Training and Optimization...")
        
        best_results = {}
        best_accuracy = 0
        best_model_info = None
        
        # 4.1 Advanced base models
        try:
            advanced_models = self.build_advanced_models(X_train, X_test, y_train, y_test, use_hyperopt=True)
            
            for model_name, model_result in advanced_models.items():
                if model_result and 'accuracy' in model_result:
                    accuracy = model_result['accuracy']
                    best_results[f'Advanced_{model_name}'] = model_result
                    
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_model_info = {
                            'name': f'Advanced_{model_name}',
                            'accuracy': accuracy,
                            'result': model_result
                        }
        except Exception as e:
            print(f"  Advanced model training failed: {e}")
        
        # 4.2 Ensemble model
        try:
            ensemble_result = self.build_ensemble_model(X_train, X_test, y_train, y_test)
            
            if ensemble_result and 'accuracy' in ensemble_result:
                accuracy = ensemble_result['accuracy']
                best_results['Ensemble'] = ensemble_result
                
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_model_info = {
                        'name': 'Ensemble',
                        'accuracy': accuracy,
                        'result': ensemble_result
                    }
        except Exception as e:
            print(f"  Ensemble model training failed: {e}")
        
        # 5. Results evaluation and detailed data saving
        print(f"\n📊 Step 5: Results Evaluation and Data Saving...")
        
        # Save detailed analysis data for visualization
        try:
            self.save_detailed_analysis_data(symbol, enhanced_df, X_selected, y, 
                                           X_train, X_test, y_train, y_test,
                                           selected_features, best_results, best_model_info)
        except Exception as e:
            print(f"  ⚠️ Data saving failed: {e}")
        
        analysis_results = {
            'symbol': symbol,
            'target_accuracy': target_accuracy,
            'data_size': len(enhanced_df),
            'feature_count': len(selected_features),
            'model_results': best_results,
            'best_model': best_model_info,
            'achieved_target': best_accuracy >= target_accuracy,
            'best_accuracy': best_accuracy,
            'selected_features': list(selected_features),
            'data_date_range': {
                'start': enhanced_df.index.min().strftime('%Y-%m-%d') if hasattr(enhanced_df.index, 'min') else None,
                'end': enhanced_df.index.max().strftime('%Y-%m-%d') if hasattr(enhanced_df.index, 'max') else None
            },
            'class_distribution': y.value_counts().to_dict()
        }
        
        # Output results summary
        print(f"\n🏆 {symbol} Enhanced Analysis Results:")
        print(f"  Best Accuracy: {best_accuracy:.1%}")
        
        if analysis_results['achieved_target']:
            print(f"  🎉 Successfully achieved target accuracy {target_accuracy:.1%}!")
        else:
            print(f"  📈 Did not achieve target accuracy {target_accuracy:.1%}")
        
        if best_model_info:
            print(f"  Best Model: {best_model_info['name']}")
        
        print(f"  Features Used: {len(selected_features)}")
        print(f"  Data Samples: {len(enhanced_df)}")
        print(f"  💾 Detailed data saved for visualization")
        
        return analysis_results
    
    def save_detailed_analysis_data(self, symbol, enhanced_df, X_selected, y, 
                                   X_train, X_test, y_train, y_test,
                                   selected_features, best_results, best_model_info):
        """
        Save detailed analysis data for visualization
        
        Args:
            symbol: Stock symbol
            enhanced_df: Enhanced dataframe with all features
            X_selected, y: Selected features and target
            X_train, X_test, y_train, y_test: Train/test splits
            selected_features: List of selected feature names
            best_results: All model results
            best_model_info: Best model information
        """
        import os
        import json
        
        # Create visualization data directory
        viz_dir = f"processed_data/visualization_data/{symbol}"
        os.makedirs(viz_dir, exist_ok=True)
        
        print(f"  💾 Saving detailed data to {viz_dir}/...")
        
        try:
            # 1. Save enhanced dataframe with features and target
            enhanced_with_target = enhanced_df.copy()
            enhanced_with_target['price_direction'] = y
            enhanced_with_target['dataset_split'] = ['train'] * len(X_train) + ['test'] * len(X_test)
            enhanced_with_target.to_csv(f"{viz_dir}/enhanced_features_data.csv")
            
            # 2. Save feature metadata
            feature_metadata = {
                'selected_features': list(selected_features),
                'total_features': len(enhanced_df.columns),
                'feature_categories': {
                    'price_features': [f for f in selected_features if any(p in f.lower() for p in ['close', 'open', 'high', 'low', 'price'])],
                    'volume_features': [f for f in selected_features if 'volume' in f.lower()],
                    'technical_features': [f for f in selected_features if any(t in f for t in ['RSI', 'MACD', 'BB', 'SMA', 'EMA'])],
                    'emotion_features': [f for f in selected_features if any(e in f.lower() for e in ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise'])],
                    'time_features': [f for f in selected_features if any(t in f.lower() for t in ['weekday', 'month', 'quarter', 'monday', 'friday'])]
                },
                'target_info': {
                    'class_distribution': y.value_counts().to_dict(),
                    'class_names': {0: 'Down', 1: 'Up'}
                }
            }
            
            with open(f"{viz_dir}/feature_metadata.json", 'w') as f:
                json.dump(feature_metadata, f, indent=2)
            
            # 3. Save train/test split information
            split_info = {
                'train_size': len(X_train),
                'test_size': len(X_test),
                'split_ratio': len(X_train) / len(X_selected),
                'train_date_range': {
                    'start': X_train.index.min().strftime('%Y-%m-%d') if hasattr(X_train.index, 'min') else None,
                    'end': X_train.index.max().strftime('%Y-%m-%d') if hasattr(X_train.index, 'max') else None
                },
                'test_date_range': {
                    'start': X_test.index.min().strftime('%Y-%m-%d') if hasattr(X_test.index, 'min') else None,
                    'end': X_test.index.max().strftime('%Y-%m-%d') if hasattr(X_test.index, 'max') else None
                },
                'train_class_distribution': y_train.value_counts().to_dict(),
                'test_class_distribution': y_test.value_counts().to_dict()
            }
            
            with open(f"{viz_dir}/split_info.json", 'w') as f:
                json.dump(split_info, f, indent=2)
            
            # 4. Save model results summary
            model_summary = {}
            prediction_details = {}
            
            for model_name, result in best_results.items():
                if result and 'accuracy' in result:
                    # Basic metrics
                    model_summary[model_name] = {
                        'accuracy': float(result['accuracy']),
                        'auc_score': float(result.get('auc_score', 0)),
                        'cv_mean': float(result.get('cv_mean', 0)),
                        'cv_std': float(result.get('cv_std', 0)),
                        'best_params': result.get('best_params', {})
                    }
                    
                    # Prediction details
                    if 'y_pred' in result and 'y_pred_proba' in result:
                        predictions_df = pd.DataFrame({
                            'actual': y_test,
                            'predicted': result['y_pred'],
                            'probability': result['y_pred_proba'],
                            'correct': (result['y_pred'] == y_test).astype(int),
                            'confidence': np.abs(result['y_pred_proba'] - 0.5) * 2  # Confidence score 0-1
                        }, index=X_test.index)
                        
                        predictions_df.to_csv(f"{viz_dir}/{model_name}_predictions.csv")
                        
                        # Summary statistics for this model
                        prediction_details[model_name] = {
                            'correct_predictions': int((result['y_pred'] == y_test).sum()),
                            'total_predictions': len(y_test),
                            'high_confidence_correct': int(((result['y_pred'] == y_test) & (np.abs(result['y_pred_proba'] - 0.5) > 0.2)).sum()),
                            'low_confidence_errors': int(((result['y_pred'] != y_test) & (np.abs(result['y_pred_proba'] - 0.5) < 0.1)).sum()),
                            'avg_confidence': float(np.mean(np.abs(result['y_pred_proba'] - 0.5) * 2))
                        }
                    
                    # Feature importance (if available)
                    if 'feature_importance' in result:
                        importance_df = pd.DataFrame([
                            {'feature': feature, 'importance': importance}
                            for feature, importance in result['feature_importance'].items()
                        ]).sort_values('importance', ascending=False)
                        
                        importance_df.to_csv(f"{viz_dir}/{model_name}_feature_importance.csv", index=False)
            
            # Save model summary
            with open(f"{viz_dir}/model_summary.json", 'w') as f:
                json.dump(model_summary, f, indent=2)
            
            with open(f"{viz_dir}/prediction_details.json", 'w') as f:
                json.dump(prediction_details, f, indent=2)
            
            # 5. Save best model detailed info
            if best_model_info:
                best_model_detail = {
                    'name': best_model_info['name'],
                    'accuracy': float(best_model_info['accuracy']),
                    'result_summary': {
                        'achieved_target': best_model_info['accuracy'] >= 0.6,
                        'accuracy_vs_target': float(best_model_info['accuracy'] - 0.6),
                        'confidence_level': 'High' if best_model_info['accuracy'] > 0.65 else 'Medium' if best_model_info['accuracy'] > 0.55 else 'Low'
                    }
                }
                
                with open(f"{viz_dir}/best_model_info.json", 'w') as f:
                    json.dump(best_model_detail, f, indent=2)
            
            print(f"    ✅ Enhanced features data saved")
            print(f"    ✅ Feature metadata saved ({len(selected_features)} features)")
            print(f"    ✅ Train/test split info saved")
            print(f"    ✅ Model results saved ({len(model_summary)} models)")
            print(f"    ✅ Prediction details saved")
            
        except Exception as e:
            print(f"    ❌ Error saving detailed data: {e}")
            import traceback
            traceback.print_exc()