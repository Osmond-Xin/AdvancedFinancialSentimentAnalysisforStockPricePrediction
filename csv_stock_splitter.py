#!/usr/bin/env python3
"""
CSV Stock Symbol Splitter

This script splits the large FNSPID news CSV file (23GB) into separate files
based on stock_symbol values. Each unique stock_symbol gets its own CSV file.

Features:
- Memory-efficient chunked processing for large files
- Automatic output directory creation
- Progress tracking and logging
- Skips records with empty/null stock_symbol values
- Preserves original CSV structure and headers
- Resume capability (appends to existing files)

Output format: {stock_symbol}_news.csv
"""

import os
import sys
import pandas as pd
import logging
from pathlib import Path
import gc

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('csv_splitter.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class CSVStockSplitter:
    def __init__(self, 
                 input_csv_path: str = "/Users/xin/Documents/Temp/financial_data/nasdaq_exteral_data.csv",
                 output_dir: str = "/Users/xin/Documents/Temp/financial_data/split_news_data",
                 chunk_size: int = 10000):
        """
        Initialize the CSV splitter
        
        Args:
            input_csv_path: Path to the large input CSV file (23GB)
            output_dir: Directory to save split CSV files
            chunk_size: Number of records to process per chunk
        """
        self.input_csv_path = input_csv_path
        self.output_dir = Path(output_dir)
        self.chunk_size = chunk_size
        
        # Statistics tracking
        self.total_processed = 0
        self.total_skipped = 0
        self.unique_stocks_seen = 0
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {self.output_dir.absolute()}")
        
    def validate_input_file(self) -> bool:
        """Validate that input CSV file exists"""
        if not os.path.exists(self.input_csv_path):
            logger.error(f"Input CSV file not found: {self.input_csv_path}")
            return False
            
        file_size_gb = os.path.getsize(self.input_csv_path) / (1024**3)
        logger.info(f"Input file size: {file_size_gb:.2f} GB")
        return True
        
    def get_output_filename(self, stock_symbol: str) -> Path:
        """Get output filename for a stock symbol"""
        # Sanitize stock symbol for filename (remove invalid characters)
        safe_symbol = "".join(c for c in stock_symbol if c.isalnum() or c in "._-")
        return self.output_dir / f"{safe_symbol}_news.csv"
        
    def write_chunk_to_files(self, chunk_df: pd.DataFrame) -> tuple:
        """
        Write chunk data to appropriate stock-specific CSV files
        
        Args:
            chunk_df: DataFrame chunk to process
            
        Returns:
            Tuple of (processed_count, skipped_count, new_stocks_count)
        """
        processed_count = 0
        skipped_count = 0
        new_stocks_count = 0
        
        # Filter out null/empty stock symbols early to reduce memory
        # Convert to string first to handle mixed data types
        chunk_df['Stock_symbol'] = chunk_df['Stock_symbol'].astype(str)
        valid_mask = (chunk_df['Stock_symbol'].notna() & 
                     (chunk_df['Stock_symbol'] != '') & 
                     (chunk_df['Stock_symbol'] != 'nan') &
                     (chunk_df['Stock_symbol'].str.strip() != ''))
        valid_df = chunk_df[valid_mask]
        skipped_count = len(chunk_df) - len(valid_df)
        
        if len(valid_df) == 0:
            return processed_count, skipped_count, new_stocks_count
        
        # Process each unique stock symbol in this chunk
        unique_symbols = valid_df['Stock_symbol'].unique()
        
        for stock_symbol in unique_symbols:
            try:
                # Get rows for this stock symbol
                symbol_rows = valid_df[valid_df['Stock_symbol'] == stock_symbol]
                output_file = self.get_output_filename(stock_symbol)
                
                # Check if this is a new stock file
                is_new_file = not output_file.exists()
                if is_new_file:
                    new_stocks_count += 1
                
                # Write to CSV (append mode)
                symbol_rows.to_csv(
                    output_file,
                    mode='a',
                    header=is_new_file,
                    index=False,
                    encoding='utf-8'
                )
                
                # Track processed count
                record_count = len(symbol_rows)
                processed_count += record_count
                
                logger.debug(f"Wrote {record_count} records to {output_file.name}")
                
                # Explicitly delete to free memory
                del symbol_rows
                
            except Exception as e:
                logger.error(f"Error writing to file for {stock_symbol}: {e}")
                symbol_count = len(valid_df[valid_df['Stock_symbol'] == stock_symbol])
                skipped_count += symbol_count
                processed_count -= symbol_count
                continue
        
        # Clear references to help garbage collection
        del valid_df, unique_symbols
        
        return processed_count, skipped_count, new_stocks_count
        
    def process_csv_file(self) -> bool:
        """
        Process the large CSV file in chunks and split by stock_symbol
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Starting to split CSV file: {self.input_csv_path}")
            logger.info(f"Chunk size: {self.chunk_size}")
            
            chunk_number = 0
            
            # Process CSV in chunks to manage memory
            for chunk_df in pd.read_csv(self.input_csv_path, chunksize=self.chunk_size, low_memory=True):
                chunk_number += 1
                logger.info(f"Processing chunk {chunk_number} with {len(chunk_df)} records...")
                
                # Process this chunk
                processed_count, skipped_count, new_stocks_count = self.write_chunk_to_files(chunk_df)
                
                # Update totals
                self.total_processed += processed_count
                self.total_skipped += skipped_count
                self.unique_stocks_seen += new_stocks_count
                
                # Log progress every 100 chunks to reduce logging overhead
                if chunk_number % 100 == 0 or new_stocks_count > 0:
                    logger.info(f"Chunk {chunk_number}: Processed {processed_count}, Skipped {skipped_count}")
                    logger.info(f"Total so far: Processed {self.total_processed:,}, Skipped {self.total_skipped:,}")
                    logger.info(f"New stock files created in this chunk: {new_stocks_count}")
                
                # Clear chunk from memory explicitly
                del chunk_df
                
                # Force garbage collection every 50 chunks
                if chunk_number % 50 == 0:
                    gc.collect()
                
            return True
            
        except Exception as e:
            logger.error(f"Error processing CSV file: {e}")
            return False
            
    def print_summary(self):
        """Print processing summary"""
        logger.info("\n" + "="*50)
        logger.info("PROCESSING SUMMARY")
        logger.info("="*50)
        logger.info(f"Total records processed: {self.total_processed:,}")
        logger.info(f"Total records skipped (empty stock_symbol): {self.total_skipped:,}")
        logger.info(f"New stock files created during processing: {self.unique_stocks_seen}")
                
        logger.info(f"\nOutput directory: {self.output_dir.absolute()}")
        
        # Count actual output files
        output_files = list(self.output_dir.glob("*_news.csv"))
        logger.info(f"Total CSV files in output directory: {len(output_files)}")
        
        if output_files:
            # Show sample files and their sizes
            logger.info(f"Sample output files ({min(5, len(output_files))} of {len(output_files)}):")
            sorted_files = sorted(output_files, key=lambda x: x.stat().st_size, reverse=True)
            for file_path in sorted_files[:5]:
                file_size_mb = file_path.stat().st_size / (1024**2)
                logger.info(f"  - {file_path.name} ({file_size_mb:.1f} MB)")
        
        # Calculate total output size
        total_size_gb = sum(f.stat().st_size for f in output_files) / (1024**3)
        logger.info(f"Total output size: {total_size_gb:.2f} GB")
            
    def run(self) -> bool:
        """
        Main execution method
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info("Starting CSV Stock Symbol Splitter...")
            
            # Validate input file
            if not self.validate_input_file():
                return False
                
            # Process the CSV file
            success = self.process_csv_file()
            
            # Print summary
            self.print_summary()
            
            return success
            
        except Exception as e:
            logger.error(f"Unexpected error in main execution: {e}")
            return False

def main():
    """Main entry point"""
    # Configuration - you can modify these parameters
    input_csv = "/Users/xin/Documents/Temp/financial_data/nasdaq_exteral_data.csv"
    output_directory = "/Users/xin/Documents/Temp/financial_data//split_news_data"
    chunk_size = 5000  # Reduced chunk size for better memory management
    
    # Create splitter instance
    splitter = CSVStockSplitter(
        input_csv_path=input_csv,
        output_dir=output_directory,
        chunk_size=chunk_size
    )
    
    # Run the splitting process
    success = splitter.run()
    
    if success:
        logger.info("CSV splitting completed successfully!")
        sys.exit(0)
    else:
        logger.error("CSV splitting failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()