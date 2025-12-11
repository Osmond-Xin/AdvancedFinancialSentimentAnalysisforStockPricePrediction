"""
Historical Data Extraction for Streamlit Visualization
从数据库提取历史数据用于可视化界面
"""

import pandas as pd
import numpy as np
import mysql.connector
from dotenv import load_dotenv
import os
import json
from datetime import datetime, timedelta
from tqdm import tqdm

class VisualizationDataExtractor:
    """历史数据提取器，为Streamlit可视化准备数据"""
    
    def __init__(self):
        load_dotenv()
        self.db_config = {
            'host': os.getenv('DB_HOST', 'localhost'),
            'port': int(os.getenv('DB_PORT', 3306)),
            'database': os.getenv('DB_NAME'),
            'user': os.getenv('DB_USER'),
            'password': os.getenv('DB_PASSWORD'),
            'charset': 'utf8mb4',
            'autocommit': False
        }
        
        self.stock_symbols = ['NVDA', 'TSLA', 'GOOG', 'AAPL', 'MSFT', 'AMZN']
        self.emotion_columns = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
        
        # Create output directory
        self.output_dir = "processed_data/streamlit_data"
        os.makedirs(self.output_dir, exist_ok=True)
        
        print("🔍 Visualization Data Extractor Initialized")
        print(f"📊 Target Stocks: {self.stock_symbols}")
        print(f"💾 Output Directory: {self.output_dir}")
    
    def connect_to_database(self):
        """建立数据库连接"""
        try:
            connection = mysql.connector.connect(**self.db_config)
            return connection
        except Exception as e:
            print(f"❌ Database connection failed: {e}")
            return None
    
    def extract_stock_data_summary(self):
        """提取股票数据概览信息"""
        print("\n📊 Extracting stock data summary...")
        
        connection = self.connect_to_database()
        if not connection:
            return
        
        try:
            stock_data_summary = []
            
            for symbol in tqdm(self.stock_symbols, desc="Processing stocks"):
                # Get basic stock data info
                stock_query = """
                SELECT 
                    symbol,
                    COUNT(*) as record_count,
                    MIN(date) as start_date,
                    MAX(date) as end_date,
                    AVG(volume) as avg_volume,
                    MIN(close) as min_price,
                    MAX(close) as max_price,
                    AVG(close) as avg_price,
                    STDDEV(close) as price_std
                FROM stock_data 
                WHERE symbol = %s
                GROUP BY symbol
                """
                
                stock_df = pd.read_sql(stock_query, connection, params=[symbol])
                
                if not stock_df.empty:
                    stock_info = stock_df.iloc[0].to_dict()
                    
                    # Get news data info
                    news_query = """
                    SELECT 
                        COUNT(*) as news_count,
                        COUNT(DISTINCT DATE(date)) as news_days,
                        AVG(title_joy + title_anger + title_fear + title_sadness) as avg_emotion_intensity
                    FROM financial_news_symbol 
                    WHERE stock_symbol = %s AND emotion_analyzed = TRUE
                    """
                    
                    news_df = pd.read_sql(news_query, connection, params=[symbol])
                    news_info = news_df.iloc[0].to_dict() if not news_df.empty else {}
                    
                    # Combine information
                    combined_info = {**stock_info, **news_info}
                    stock_data_summary.append(combined_info)
            
            # Save summary
            summary_df = pd.DataFrame(stock_data_summary)
            summary_df.to_csv(f"{self.output_dir}/stock_data_summary.csv", index=False)
            
            # Save as JSON for easy loading
            with open(f"{self.output_dir}/stock_data_summary.json", 'w') as f:
                json.dump(summary_df.to_dict('records'), f, indent=2, default=str)
            
            print(f"✅ Stock data summary saved: {len(summary_df)} stocks")
            
        except Exception as e:
            print(f"❌ Error extracting stock data summary: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if connection.is_connected():
                connection.close()
    
    def extract_emotion_time_series(self, symbol, days_limit=None):
        """提取单个股票的情感时间序列数据"""
        print(f"\n📰 Extracting emotion time series for {symbol}...")
        
        connection = self.connect_to_database()
        if not connection:
            return
        
        try:
            # Base query for daily emotion aggregation
            base_query = """
            SELECT 
                DATE(date) as date,
                stock_symbol,
                COUNT(*) as news_count,
                AVG(title_anger) as title_anger_avg,
                AVG(title_disgust) as title_disgust_avg,
                AVG(title_fear) as title_fear_avg,
                AVG(title_joy) as title_joy_avg,
                AVG(title_neutral) as title_neutral_avg,
                AVG(title_sadness) as title_sadness_avg,
                AVG(title_surprise) as title_surprise_avg,
                AVG(content_anger) as content_anger_avg,
                AVG(content_disgust) as content_disgust_avg,
                AVG(content_fear) as content_fear_avg,
                AVG(content_joy) as content_joy_avg,
                AVG(content_neutral) as content_neutral_avg,
                AVG(content_sadness) as content_sadness_avg,
                AVG(content_surprise) as content_surprise_avg,
                MAX(title_anger) as title_anger_max,
                MAX(title_joy) as title_joy_max,
                MAX(title_fear) as title_fear_max,
                MAX(title_sadness) as title_sadness_max,
                STDDEV(title_joy) as title_joy_std,
                STDDEV(title_anger) as title_anger_std
            FROM financial_news_symbol 
            WHERE stock_symbol = %s AND emotion_analyzed = 1
            """
            
            params = [symbol]
            
            if days_limit:
                base_query += " AND date >= DATE_SUB(NOW(), INTERVAL %s DAY)"
                params.append(days_limit)
            
            base_query += """ 
            GROUP BY DATE(date), stock_symbol 
            ORDER BY date
            """
            
            emotion_df = pd.read_sql(base_query, connection, params=params)
            
            if not emotion_df.empty:
                # Add derived emotion features
                emotion_df['date'] = pd.to_datetime(emotion_df['date'])
                
                # Calculate combined emotion metrics
                for emotion in self.emotion_columns:
                    title_col = f'title_{emotion}_avg'
                    content_col = f'content_{emotion}_avg'
                    
                    if title_col in emotion_df.columns and content_col in emotion_df.columns:
                        emotion_df[f'combined_{emotion}_avg'] = (emotion_df[title_col] + emotion_df[content_col]) / 2
                
                # Calculate multiple emotion intensity metrics
                emotion_cols = [f'combined_{emotion}_avg' for emotion in self.emotion_columns if f'combined_{emotion}_avg' in emotion_df.columns]
                non_neutral_cols = [col for col in emotion_cols if 'neutral' not in col]
                positive_cols = [f'combined_{emotion}_avg' for emotion in ['joy', 'surprise'] if f'combined_{emotion}_avg' in emotion_df.columns]
                negative_cols = [f'combined_{emotion}_avg' for emotion in ['anger', 'fear', 'sadness', 'disgust'] if f'combined_{emotion}_avg' in emotion_df.columns]
                
                if emotion_cols:
                    # Multiple intensity calculations for compatibility
                    emotion_df['emotion_intensity_euclidean'] = emotion_df[emotion_cols].pow(2).sum(axis=1).pow(0.5)  # Original method
                    emotion_df['emotion_intensity'] = emotion_df[non_neutral_cols].sum(axis=1)  # Simple sum (matches Streamlit)
                    emotion_df['emotion_diversity'] = emotion_df[emotion_cols].std(axis=1)
                    emotion_df['dominant_emotion'] = emotion_df[emotion_cols].idxmax(axis=1).str.replace('combined_', '').str.replace('_avg', '')
                    
                    # Additional emotion metrics
                    if positive_cols and negative_cols:
                        emotion_df['emotion_polarity'] = emotion_df[positive_cols].sum(axis=1) - emotion_df[negative_cols].sum(axis=1)
                        emotion_df['emotion_activity'] = emotion_df[non_neutral_cols].sum(axis=1)
                        
                        # Weighted intensity (emphasize strong emotions)
                        weights = {
                            'combined_anger_avg': 1.2,
                            'combined_fear_avg': 1.2, 
                            'combined_sadness_avg': 1.1,
                            'combined_joy_avg': 1.0,
                            'combined_surprise_avg': 0.8,
                            'combined_disgust_avg': 1.0
                        }
                        emotion_df['weighted_emotion_intensity'] = sum(
                            emotion_df[col] * weights.get(col, 1.0) for col in non_neutral_cols if col in weights
                        )
                
                # Add time-based rolling features
                if 'emotion_intensity' in emotion_df.columns:
                    emotion_df['emotion_intensity_change'] = emotion_df['emotion_intensity'].diff().fillna(0)
                    emotion_df['emotion_intensity_3day'] = emotion_df['emotion_intensity'].rolling(3, min_periods=1).mean()
                    emotion_df['emotion_intensity_7day'] = emotion_df['emotion_intensity'].rolling(7, min_periods=1).mean()
                    emotion_df['emotion_volatility'] = emotion_df['emotion_intensity'].rolling(7, min_periods=1).std().fillna(0)
                
                emotion_df['news_count_3day'] = emotion_df['news_count'].rolling(3, min_periods=1).mean()
                
                # Save individual symbol data
                emotion_df.to_csv(f"{self.output_dir}/{symbol}_emotion_timeseries.csv", index=False)
                print(f"  ✅ {symbol} emotion time series saved: {len(emotion_df)} days")
                
                return emotion_df
            else:
                print(f"  ⚠️ No emotion data found for {symbol}")
                return pd.DataFrame()
                
        except Exception as e:
            print(f"  ❌ Error extracting emotion data for {symbol}: {e}")
            return pd.DataFrame()
        finally:
            if connection.is_connected():
                connection.close()
    
    def extract_all_emotion_data(self):
        """提取所有股票的情感数据"""
        print("\n📊 Extracting emotion data for all stocks...")
        
        all_emotion_data = []
        
        for symbol in self.stock_symbols:
            emotion_df = self.extract_emotion_time_series(symbol, days_limit=365)  # Last year
            if not emotion_df.empty:
                all_emotion_data.append(emotion_df)
        
        if all_emotion_data:
            # Combine all emotion data
            combined_emotion_df = pd.concat(all_emotion_data, ignore_index=True)
            combined_emotion_df.to_csv(f"{self.output_dir}/all_stocks_emotion_timeseries.csv", index=False)
            
            # Create emotion correlation matrix
            emotion_features = [col for col in combined_emotion_df.columns if 'combined_' in col and '_avg' in col]
            if emotion_features:
                correlation_matrix = combined_emotion_df[emotion_features].corr()
                correlation_matrix.to_csv(f"{self.output_dir}/emotion_correlation_matrix.csv")
            
            print(f"✅ Combined emotion data saved: {len(combined_emotion_df)} records")
    
    def extract_stock_price_with_targets(self, symbol):
        """提取股票价格数据及次日涨跌目标"""
        print(f"\n📈 Extracting stock price data for {symbol}...")
        
        connection = self.connect_to_database()
        if not connection:
            return
        
        try:
            price_query = """
            SELECT 
                date,
                symbol,
                open,
                high,
                low,
                close,
                adj_close,
                volume
            FROM stock_data 
            WHERE symbol = %s
            ORDER BY date
            """
            
            price_df = pd.read_sql(price_query, connection, params=[symbol])
            
            if not price_df.empty:
                # Calculate daily returns and next day targets
                price_df['date'] = pd.to_datetime(price_df['date'])
                price_df['daily_return'] = price_df['close'].pct_change()
                price_df['next_day_return'] = price_df['daily_return'].shift(-1)
                price_df['price_direction'] = (price_df['next_day_return'] > 0).astype(int)
                
                # Add technical indicators (basic)
                price_df['sma_5'] = price_df['close'].rolling(5).mean()
                price_df['sma_20'] = price_df['close'].rolling(20).mean()
                price_df['volatility_20'] = price_df['daily_return'].rolling(20).std()
                
                # Add volume indicators
                price_df['volume_sma_20'] = price_df['volume'].rolling(20).mean()
                price_df['volume_ratio'] = price_df['volume'] / price_df['volume_sma_20']
                
                # Save
                price_df.to_csv(f"{self.output_dir}/{symbol}_price_with_targets.csv", index=False)
                print(f"  ✅ {symbol} price data saved: {len(price_df)} records")
                
                return price_df
            else:
                print(f"  ⚠️ No price data found for {symbol}")
                return pd.DataFrame()
                
        except Exception as e:
            print(f"  ❌ Error extracting price data for {symbol}: {e}")
            return pd.DataFrame()
        finally:
            if connection.is_connected():
                connection.close()
    
    def extract_all_price_data(self):
        """提取所有股票的价格数据"""
        print("\n📊 Extracting price data for all stocks...")
        
        for symbol in self.stock_symbols:
            self.extract_stock_price_with_targets(symbol)
    
    def extract_sample_news_data(self, limit_per_stock=100):
        """提取新闻样本数据用于案例展示"""
        print(f"\n📰 Extracting sample news data ({limit_per_stock} per stock)...")
        
        connection = self.connect_to_database()
        if not connection:
            return
        
        try:
            all_news_samples = []
            
            for symbol in tqdm(self.stock_symbols, desc="Processing news samples"):
                news_query = """
                SELECT 
                    date,
                    stock_symbol,
                    article_title,
                    title_anger, title_disgust, title_fear, title_joy,
                    title_neutral, title_sadness, title_surprise,
                    content_anger, content_disgust, content_fear, content_joy,
                    content_neutral, content_sadness, content_surprise
                FROM financial_news_symbol 
                WHERE stock_symbol = %s AND emotion_analyzed = TRUE
                ORDER BY RAND()
                LIMIT %s
                """
                
                news_df = pd.read_sql(news_query, connection, params=[symbol, limit_per_stock])
                
                if not news_df.empty:
                    # Calculate emotion intensity for each news
                    emotion_cols = [f'title_{emotion}' for emotion in self.emotion_columns]
                    news_df['emotion_intensity'] = news_df[emotion_cols].pow(2).sum(axis=1).pow(0.5)
                    
                    # Find dominant emotion
                    news_df['dominant_emotion'] = news_df[emotion_cols].idxmax(axis=1).str.replace('title_', '')
                    
                    all_news_samples.append(news_df)
            
            if all_news_samples:
                combined_news_df = pd.concat(all_news_samples, ignore_index=True)
                combined_news_df.to_csv(f"{self.output_dir}/sample_news_with_emotions.csv", index=False)
                
                # Create high/low emotion samples
                high_emotion_df = combined_news_df.nlargest(50, 'emotion_intensity')
                low_emotion_df = combined_news_df.nsmallest(50, 'emotion_intensity')
                
                high_emotion_df.to_csv(f"{self.output_dir}/high_emotion_news_samples.csv", index=False)
                low_emotion_df.to_csv(f"{self.output_dir}/low_emotion_news_samples.csv", index=False)
                
                print(f"✅ News samples saved: {len(combined_news_df)} articles")
                print(f"  📊 High emotion samples: {len(high_emotion_df)}")
                print(f"  📊 Low emotion samples: {len(low_emotion_df)}")
            
        except Exception as e:
            print(f"❌ Error extracting news samples: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if connection.is_connected():
                connection.close()
    
    def create_dataset_overview(self):
        """创建数据集总览信息"""
        print("\n📋 Creating dataset overview...")
        
        try:
            # Read existing results summary
            results_file = "processed_data/enhanced_analysis_all_stocks_results.csv"
            if os.path.exists(results_file):
                results_df = pd.read_csv(results_file)
                
                overview_data = {
                    'project_info': {
                        'title': 'Advanced Financial Sentiment Analysis System',
                        'description': 'Stock price prediction using 7-dimensional emotion analysis',
                        'target_accuracy': 0.6,
                        'stocks_analyzed': len(results_df),
                        'stocks_meeting_target': len(results_df[results_df['achieved_target'] == True]),
                        'best_accuracy': float(results_df['accuracy'].max()),
                        'worst_accuracy': float(results_df['accuracy'].min()),
                        'average_accuracy': float(results_df['accuracy'].mean())
                    },
                    'model_info': {
                        'algorithms_used': ['XGBoost', 'LightGBM', 'Neural Networks', 'Ensemble'],
                        'feature_engineering': '50+ engineered features',
                        'emotion_dimensions': 7,
                        'emotion_types': self.emotion_columns,
                        'technical_indicators': ['RSI', 'MACD', 'Bollinger Bands', 'SMA', 'EMA'],
                        'target_variable': 'Next day price direction (binary classification)'
                    },
                    'data_sources': {
                        'stock_data_table': 'MySQL stock_data table',
                        'news_data_table': 'MySQL financial_news_symbol table',
                        'time_period': 'Historical data analysis',
                        'prediction_horizon': '1 day ahead',
                        'train_test_split': '75% / 25%'
                    }
                }
                
                # Save overview
                with open(f"{self.output_dir}/dataset_overview.json", 'w') as f:
                    json.dump(overview_data, f, indent=2)
                
                print("✅ Dataset overview saved")
            else:
                print("⚠️ Results file not found, skipping overview creation")
                
        except Exception as e:
            print(f"❌ Error creating dataset overview: {e}")
    
    def run_full_extraction(self):
        """运行完整的数据提取流程"""
        print("🚀 Starting full data extraction for Streamlit visualization...")
        print("=" * 70)
        
        try:
            # 1. Extract basic stock data summary
            self.extract_stock_data_summary()
            
            # 2. Extract all emotion time series
            self.extract_all_emotion_data()
            
            # 3. Extract all price data
            self.extract_all_price_data()
            
            # 4. Extract sample news data
            self.extract_sample_news_data()
            
            # 5. Create overview
            self.create_dataset_overview()
            
            print("\n" + "=" * 70)
            print("🎉 Full data extraction completed!")
            print(f"📁 All data saved to: {self.output_dir}")
            print("🔍 Available datasets:")
            
            # List created files
            for file in sorted(os.listdir(self.output_dir)):
                if file.endswith(('.csv', '.json')):
                    file_path = os.path.join(self.output_dir, file)
                    size = os.path.getsize(file_path) / 1024  # KB
                    print(f"  📄 {file} ({size:.1f} KB)")
            
        except Exception as e:
            print(f"❌ Full extraction failed: {e}")
            import traceback
            traceback.print_exc()


def main():
    """主程序入口"""
    extractor = VisualizationDataExtractor()
    extractor.run_full_extraction()


if __name__ == "__main__":
    main()