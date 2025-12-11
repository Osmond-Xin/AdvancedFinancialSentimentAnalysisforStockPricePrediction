#!/usr/bin/env python3
"""
Symbol-based Financial News Emotion Analysis Batch Processor

This script processes financial news data from multiple CSV files in a directory and stores 
emotion analysis results in MySQL database with support for resumable processing based on row counts.

Changes from original emotion_batch_processor.py:
1. Reads from multiple CSV files in /Users/xin/Documents/Temp/financial_data/split_news_data/Magnificent/
2. Inserts into financial_news_symbol table instead of financial_news
3. Resumable processing based on row count comparison rather than URL duplication
4. Allows duplicate URLs to be inserted

Features:
- Batch processing with configurable batch size
- Resumable processing (checks row counts for each symbol)
- Environment variable configuration for database connection  
- Integration with emotion_analyzer.py model
- Robust error handling and logging

Database connection uses environment variables:
- DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
"""

import os
import sys
import logging
import traceback
import glob
import pandas as pd
import mysql.connector
from mysql.connector import Error
from typing import List, Dict, Tuple

# Import our emotion analyzer
from .emotion_analyzer import EmotionAnalyzer
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('symbol_emotion_processing.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class SymbolEmotionProcessor:
    def __init__(self, batch_size: int = 100):
        """
        Initialize the symbol emotion processor
        
        Args:
            batch_size: Number of records to process in each batch
        """
        self.batch_size = batch_size
        self.db_connection = None
        self.emotion_analyzer = None
        
        # Database configuration from environment variables
        self.db_config = {
            'host': os.getenv('DB_HOST', 'localhost'),
            'port': int(os.getenv('DB_PORT', 3306)),
            'database': os.getenv('DB_NAME'),
            'user': os.getenv('DB_USER'),
            'password': os.getenv('DB_PASSWORD'),
            'charset': 'utf8mb4',
            'autocommit': False
        }
        
        # CSV files directory path
        self.csv_directory = "/Users/xin/Documents/Temp/financial_data/split_news_data/Magnificent/"
        
        # Emotion labels that the model returns
        self.emotion_labels = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
        
    def validate_environment(self) -> bool:
        """Validate required environment variables are set"""
        required_vars = ['DB_HOST', 'DB_NAME', 'DB_USER', 'DB_PASSWORD']
        missing_vars = [var for var in required_vars if not os.getenv(var)]
        
        if missing_vars:
            logger.error(f"Missing required environment variables: {missing_vars}")
            return False
            
        return True
        
    def connect_database(self) -> bool:
        """Establish database connection"""
        try:
            self.db_connection = mysql.connector.connect(**self.db_config)
            if self.db_connection.is_connected():
                logger.info("Successfully connected to MySQL database")
                return True
        except Error as e:
            logger.error(f"Error connecting to MySQL: {e}")
            return False
            
    def disconnect_database(self):
        """Close database connection"""
        if self.db_connection and self.db_connection.is_connected():
            self.db_connection.close()
            logger.info("Database connection closed")
            
    def initialize_emotion_analyzer(self) -> bool:
        """Initialize and load the emotion analysis model"""
        try:
            self.emotion_analyzer = EmotionAnalyzer()
            self.emotion_analyzer.load_model()
            logger.info("Emotion analyzer initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize emotion analyzer: {e}")
            return False
            
    def get_symbol_count_in_db(self, symbol: str) -> int:
        """Get count of records for a specific symbol in database"""
        try:
            cursor = self.db_connection.cursor()
            cursor.execute("SELECT COUNT(*) FROM financial_news_symbol WHERE stock_symbol = %s", (symbol,))
            count = cursor.fetchone()[0]
            cursor.close()
            logger.info(f"Found {count} records for symbol {symbol} in database")
            return count
        except Error as e:
            logger.error(f"Error getting symbol count for {symbol}: {e}")
            return 0
            
    def get_csv_files(self) -> List[str]:
        """Get list of all CSV files in the directory"""
        csv_pattern = os.path.join(self.csv_directory, "*.csv")
        csv_files = glob.glob(csv_pattern)
        logger.info(f"Found {len(csv_files)} CSV files in {self.csv_directory}")
        return csv_files
        
    def extract_symbol_from_filename(self, filepath: str) -> str:
        """Extract stock symbol from CSV filename (e.g., AAPL_news.csv -> AAPL)"""
        filename = os.path.basename(filepath)
        # Remove .csv extension and _news suffix if present
        symbol = filename.replace('.csv', '').replace('_news', '')
        return symbol.upper()
        
    def get_csv_row_count(self, filepath: str) -> int:
        """Get total row count of CSV file (excluding header)"""
        try:
            # Use a more memory-efficient way to count rows
            with open(filepath, 'r', encoding='utf-8') as f:
                row_count = sum(1 for line in f) - 1  # Subtract 1 for header
            logger.info(f"CSV file {filepath} has {row_count} rows")
            return row_count
        except Exception as e:
            logger.error(f"Error counting rows in {filepath}: {e}")
            return 0
            
    def should_process_file(self, filepath: str) -> Tuple[bool, int]:
        """
        Determine if file should be processed and how many rows to skip
        
        Returns:
            Tuple of (should_process, rows_to_skip)
        """
        symbol = self.extract_symbol_from_filename(filepath)
        csv_row_count = self.get_csv_row_count(filepath)
        db_row_count = self.get_symbol_count_in_db(symbol)
        
        if csv_row_count <= db_row_count:
            logger.info(f"Skipping {filepath}: CSV has {csv_row_count} rows, DB has {db_row_count} rows")
            return False, 0
        else:
            rows_to_skip = db_row_count
            rows_to_process = csv_row_count - db_row_count
            logger.info(f"Processing {filepath}: Need to insert {rows_to_process} rows (skipping first {rows_to_skip})")
            return True, rows_to_skip
            
    def analyze_text_emotions(self, text: str) -> Dict[str, float]:
        """
        Analyze emotions in text with automatic truncation
        
        Now relies on emotion_analyzer's built-in truncation for simplicity and reliability.
        For very long texts, we still use segmentation with weighted averaging.
        """
        if not text or pd.isna(text):
            return {emotion: 0.0 if emotion != 'neutral' else 1.0 for emotion in self.emotion_labels}
            
        try:
            text_str = str(text)
            
            if not self.emotion_analyzer:
                logger.warning("Emotion analyzer not available")
                return {emotion: 0.0 if emotion != 'neutral' else 1.0 for emotion in self.emotion_labels}
            
            # For most texts, just use the emotion analyzer directly (it has built-in truncation)
            # Only do segmentation for extremely long texts (>2000 chars roughly)
            if len(text_str) <= 2000:
                results = self.emotion_analyzer.analyze_emotion(text_str)
                emotion_scores = {}
                for result in results[0]:
                    emotion_scores[result['label']] = float(result['score'])
                return emotion_scores
            
            # For very long texts, use segmentation with weighted averaging
            # Split by characters first, then let emotion_analyzer handle token truncation
            segment_size = 1500  # Conservative character-based splitting
            segments = []
            segment_weights = []
            
            for i in range(0, len(text_str), segment_size):
                segment = text_str[i:i + segment_size]
                segments.append(segment)
                segment_weights.append(len(segment))
                
            # Analyze each segment
            weighted_emotions = {emotion: 0.0 for emotion in self.emotion_labels}
            total_weight = 0
            
            for segment_text, weight in zip(segments, segment_weights):
                try:
                    results = self.emotion_analyzer.analyze_emotion(segment_text)
                    
                    for result in results[0]:
                        emotion = result['label']
                        score = float(result['score'])
                        weighted_emotions[emotion] += score * weight
                    
                    total_weight += weight
                    
                except Exception as e:
                    logger.warning(f"Error analyzing segment: {e}")
                    continue
            
            # Calculate final weighted averages
            if total_weight > 0:
                for emotion in weighted_emotions:
                    weighted_emotions[emotion] /= total_weight
            else:
                weighted_emotions = {emotion: 0.0 if emotion != 'neutral' else 1.0 for emotion in self.emotion_labels}
                
            return weighted_emotions
            
        except Exception as e:
            logger.warning(f"Error analyzing text emotion: {e}")
            return {emotion: 0.0 if emotion != 'neutral' else 1.0 for emotion in self.emotion_labels}
            
    def insert_batch_records(self, records: List[Dict]) -> bool:
        """
        Insert a batch of records into the database
        
        Args:
            records: List of record dictionaries to insert
            
        Returns:
            True if successful, False otherwise
        """
        try:
            cursor = self.db_connection.cursor()
            
            # Prepare INSERT statement for financial_news_symbol table
            insert_query = """
            INSERT INTO financial_news_symbol (
                unnamed_0, date, article_title, stock_symbol, url, publisher, author, article,
                lsa_summary, luhn_summary, textrank_summary, lexrank_summary,
                title_anger, title_disgust, title_fear, title_joy, title_neutral, title_sadness, title_surprise,
                content_anger, content_disgust, content_fear, content_joy, content_neutral, content_sadness, content_surprise,
                emotion_analyzed, created_at, updated_at
            ) VALUES (
                %(unnamed_0)s, %(date)s, %(article_title)s, %(stock_symbol)s, %(url)s, %(publisher)s, %(author)s, %(article)s,
                %(lsa_summary)s, %(luhn_summary)s, %(textrank_summary)s, %(lexrank_summary)s,
                %(title_anger)s, %(title_disgust)s, %(title_fear)s, %(title_joy)s, %(title_neutral)s, %(title_sadness)s, %(title_surprise)s,
                %(content_anger)s, %(content_disgust)s, %(content_fear)s, %(content_joy)s, %(content_neutral)s, %(content_sadness)s, %(content_surprise)s,
                1, NOW(), NOW()
            )
            """
            
            # Execute batch insert
            cursor.executemany(insert_query, records)
            self.db_connection.commit()
            cursor.close()
            
            logger.info(f"Successfully inserted {len(records)} records")
            return True
            
        except Error as e:
            logger.error(f"Error inserting batch records: {e}")
            self.db_connection.rollback()
            return False
            
    def process_csv_chunk(self, chunk_df: pd.DataFrame) -> Tuple[int, int]:
        """
        Process a chunk of CSV data
        
        Args:
            chunk_df: DataFrame chunk to process
            
        Returns:
            Tuple of (processed_count, skipped_count)
        """
        processed_count = 0
        skipped_count = 0
        records_to_insert = []
        
        for _, row in chunk_df.iterrows():
            try:
                # Analyze title emotions (with truncation for very long titles)
                title_emotions = self.analyze_text_emotions(row['Article_title'])
                
                # Analyze article content emotions
                content_emotions = self.analyze_text_emotions(row['Article'])
                
                # Parse date safely
                try:
                    parsed_date = pd.to_datetime(row['Date'], errors='coerce')
                    if pd.isna(parsed_date):
                        parsed_date = None
                except:
                    parsed_date = None
                
                # Prepare record for insertion
                record = {
                    'unnamed_0': float(row['Unnamed: 0']) if pd.notna(row['Unnamed: 0']) else None,
                    'date': parsed_date,
                    'article_title': str(row['Article_title']) if pd.notna(row['Article_title']) else None,
                    'stock_symbol': str(row['Stock_symbol']) if pd.notna(row['Stock_symbol']) else None,
                    'url': str(row['Url']) if pd.notna(row['Url']) else None,
                    'publisher': str(row['Publisher']) if pd.notna(row['Publisher']) else None,
                    'author': str(row['Author']) if pd.notna(row['Author']) else None,
                    'article': str(row['Article']) if pd.notna(row['Article']) else None,
                    'lsa_summary': str(row['Lsa_summary']) if pd.notna(row['Lsa_summary']) else None,
                    'luhn_summary': str(row['Luhn_summary']) if pd.notna(row['Luhn_summary']) else None,
                    'textrank_summary': str(row['Textrank_summary']) if pd.notna(row['Textrank_summary']) else None,
                    'lexrank_summary': str(row['Lexrank_summary']) if pd.notna(row['Lexrank_summary']) else None,
                    # Title emotions
                    'title_anger': title_emotions['anger'],
                    'title_disgust': title_emotions['disgust'],
                    'title_fear': title_emotions['fear'],
                    'title_joy': title_emotions['joy'],
                    'title_neutral': title_emotions['neutral'],
                    'title_sadness': title_emotions['sadness'],
                    'title_surprise': title_emotions['surprise'],
                    # Content emotions
                    'content_anger': content_emotions['anger'],
                    'content_disgust': content_emotions['disgust'],
                    'content_fear': content_emotions['fear'],
                    'content_joy': content_emotions['joy'],
                    'content_neutral': content_emotions['neutral'],
                    'content_sadness': content_emotions['sadness'],
                    'content_surprise': content_emotions['surprise']
                }
                
                records_to_insert.append(record)
                processed_count += 1
                
            except Exception as e:
                logger.warning(f"Error processing row: {e}")
                skipped_count += 1
                continue
                
        # Insert batch if we have records
        if records_to_insert:
            success = self.insert_batch_records(records_to_insert)
            if not success:
                logger.error(f"Failed to insert batch of {len(records_to_insert)} records")
                
        return processed_count, skipped_count
        
    def process_csv_file(self, filepath: str, rows_to_skip: int) -> bool:
        """
        Process a single CSV file with resumable processing
        
        Args:
            filepath: Path to CSV file
            rows_to_skip: Number of rows to skip from the beginning
            
        Returns:
            True if successful, False otherwise
        """
        try:
            symbol = self.extract_symbol_from_filename(filepath)
            
            total_processed = 0
            total_skipped = 0
            chunk_number = 0
            
            logger.info(f"Starting to process CSV file: {filepath}")
            logger.info(f"Symbol: {symbol}, Skipping first {rows_to_skip} rows")
            logger.info(f"Batch size: {self.batch_size}")
            
            # Read CSV in chunks, skipping the specified number of rows
            for chunk_df in pd.read_csv(filepath, chunksize=self.batch_size, skiprows=range(1, rows_to_skip + 1)):
                chunk_number += 1
                logger.info(f"Processing chunk {chunk_number} with {len(chunk_df)} records...")
                
                processed_count, skipped_count = self.process_csv_chunk(chunk_df)
                
                total_processed += processed_count
                total_skipped += skipped_count
                
                logger.info(f"Chunk {chunk_number}: Processed {processed_count}, Skipped {skipped_count}")
                logger.info(f"Total so far: Processed {total_processed}, Skipped {total_skipped}")
                
            logger.info(f"File {filepath} processing complete! Total processed: {total_processed}, Total skipped: {total_skipped}")
            return True
            
        except Exception as e:
            logger.error(f"Error processing CSV file {filepath}: {e}")
            logger.error(traceback.format_exc())
            return False
            
    def process_all_files(self) -> bool:
        """
        Process all CSV files in the directory
        
        Returns:
            True if successful, False otherwise
        """
        try:
            csv_files = self.get_csv_files()
            
            if not csv_files:
                logger.warning(f"No CSV files found in {self.csv_directory}")
                return False
                
            total_files_processed = 0
            total_files_skipped = 0
            
            for filepath in csv_files:
                logger.info(f"Checking file: {filepath}")
                
                should_process, rows_to_skip = self.should_process_file(filepath)
                
                if should_process:
                    success = self.process_csv_file(filepath, rows_to_skip)
                    if success:
                        total_files_processed += 1
                    else:
                        logger.error(f"Failed to process file: {filepath}")
                else:
                    total_files_skipped += 1
                    
            logger.info(f"All files processing complete! Files processed: {total_files_processed}, Files skipped: {total_files_skipped}")
            return True
            
        except Exception as e:
            logger.error(f"Error processing all files: {e}")
            logger.error(traceback.format_exc())
            return False
            
    def run(self) -> bool:
        """
        Main execution method
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info("Starting symbol emotion processor...")
            
            # Validate environment
            if not self.validate_environment():
                return False
                
            # Connect to database
            if not self.connect_database():
                return False
                
            # Initialize emotion analyzer
            if not self.initialize_emotion_analyzer():
                return False
                
            # Process all CSV files
            success = self.process_all_files()
            
            return success
            
        except Exception as e:
            logger.error(f"Unexpected error in main execution: {e}")
            logger.error(traceback.format_exc())
            return False
            
        finally:
            # Clean up
            self.disconnect_database()
            logger.info("Processor finished")

def main():
    """Main entry point"""
    # You can adjust batch_size here - using larger batch for better performance
    processor = SymbolEmotionProcessor(batch_size=500)
    
    success = processor.run()
    
    if success:
        logger.info("Symbol batch processing completed successfully!")
        sys.exit(0)
    else:
        logger.error("Symbol batch processing failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()