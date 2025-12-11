"""
Data Validation Script for Streamlit Visualization
验证数据完整性和可视化所需数据的准备情况
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
import mysql.connector
from dotenv import load_dotenv

class DataValidator:
    """数据验证器，确保可视化所需的所有数据都已准备就绪"""
    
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
        self.required_data_files = [
            'enhanced_analysis_all_stocks_results.csv',
            'stock_data_summary.csv',
            'all_stocks_emotion_timeseries.csv',
            'sample_news_with_emotions.csv',
            'dataset_overview.json'
        ]
        
        self.validation_results = {
            'database_connectivity': False,
            'required_files': {},
            'data_quality': {},
            'visualization_readiness': {},
            'recommendations': []
        }
        
        print("🔍 Data Validation for Streamlit Visualization")
        print("=" * 60)
    
    def validate_database_connectivity(self):
        """验证数据库连接和表结构"""
        print("\n📊 Validating database connectivity...")
        
        try:
            connection = mysql.connector.connect(**self.db_config)
            cursor = connection.cursor()
            
            # Check required tables exist
            cursor.execute("SHOW TABLES")
            tables = [table[0] for table in cursor.fetchall()]
            
            required_tables = ['stock_data', 'financial_news_symbol']
            missing_tables = [table for table in required_tables if table not in tables]
            
            if missing_tables:
                print(f"❌ Missing required tables: {missing_tables}")
                self.validation_results['database_connectivity'] = False
                return False
            
            # Check data availability for each stock
            stock_data_counts = {}
            news_data_counts = {}
            
            for symbol in self.stock_symbols:
                # Stock data count
                cursor.execute("SELECT COUNT(*) FROM stock_data WHERE symbol = %s", (symbol,))
                stock_count = cursor.fetchone()[0]
                stock_data_counts[symbol] = stock_count
                
                # News data count
                cursor.execute("SELECT COUNT(*) FROM financial_news_symbol WHERE stock_symbol = %s AND emotion_analyzed = TRUE", (symbol,))
                news_count = cursor.fetchone()[0]
                news_data_counts[symbol] = news_count
            
            connection.close()
            
            # Validate counts
            min_stock_records = 100  # Minimum stock records needed
            min_news_records = 50    # Minimum news records needed
            
            issues = []
            for symbol in self.stock_symbols:
                if stock_data_counts.get(symbol, 0) < min_stock_records:
                    issues.append(f"{symbol}: insufficient stock data ({stock_data_counts.get(symbol, 0)} records)")
                
                if news_data_counts.get(symbol, 0) < min_news_records:
                    issues.append(f"{symbol}: insufficient news data ({news_data_counts.get(symbol, 0)} records)")
            
            if issues:
                print("⚠️  Data availability issues:")
                for issue in issues:
                    print(f"    - {issue}")
                self.validation_results['recommendations'].extend(issues)
            else:
                print("✅ Database connectivity and data availability validated")
                self.validation_results['database_connectivity'] = True
            
            # Store data counts for reference
            self.validation_results['data_counts'] = {
                'stock_data': stock_data_counts,
                'news_data': news_data_counts
            }
            
            return len(issues) == 0
            
        except Exception as e:
            print(f"❌ Database validation failed: {e}")
            self.validation_results['database_connectivity'] = False
            self.validation_results['recommendations'].append(f"Fix database connectivity: {str(e)}")
            return False
    
    def validate_required_files(self):
        """验证所需的数据文件是否存在"""
        print("\n📁 Validating required data files...")
        
        base_dirs = ['processed_data', 'processed_data/streamlit_data', 'processed_data/visualization_data']
        
        file_status = {}
        
        for filename in self.required_data_files:
            found = False
            file_info = {'exists': False, 'path': None, 'size': 0}
            
            # Search in different directories
            for base_dir in base_dirs:
                file_path = os.path.join(base_dir, filename)
                if os.path.exists(file_path):
                    found = True
                    file_info = {
                        'exists': True,
                        'path': file_path,
                        'size': os.path.getsize(file_path),
                        'modified': datetime.fromtimestamp(os.path.getmtime(file_path)).strftime('%Y-%m-%d %H:%M:%S')
                    }
                    break
            
            file_status[filename] = file_info
            
            if found:
                print(f"  ✅ {filename} ({file_info['size']} bytes)")
            else:
                print(f"  ❌ {filename} (missing)")
                self.validation_results['recommendations'].append(f"Generate missing file: {filename}")
        
        self.validation_results['required_files'] = file_status
        
        missing_files = [f for f, status in file_status.items() if not status['exists']]
        return len(missing_files) == 0
    
    def validate_data_quality(self):
        """验证数据质量"""
        print("\n📊 Validating data quality...")
        
        quality_checks = {}
        
        # Check model results file
        results_file = None
        for base_dir in ['processed_data', 'processed_data/streamlit_data']:
            path = os.path.join(base_dir, 'enhanced_analysis_all_stocks_results.csv')
            if os.path.exists(path):
                results_file = path
                break
        
        if results_file:
            try:
                results_df = pd.read_csv(results_file)
                
                quality_checks['model_results'] = {
                    'stocks_count': len(results_df),
                    'expected_stocks': len(self.stock_symbols),
                    'accuracy_range': {
                        'min': float(results_df['accuracy'].min()),
                        'max': float(results_df['accuracy'].max()),
                        'mean': float(results_df['accuracy'].mean())
                    },
                    'target_achievement': len(results_df[results_df['achieved_target'] == True]),
                    'complete': len(results_df) == len(self.stock_symbols)
                }
                
                if quality_checks['model_results']['complete']:
                    print(f"  ✅ Model results complete ({len(results_df)} stocks)")
                    print(f"    📈 Accuracy range: {quality_checks['model_results']['accuracy_range']['min']:.1%} - {quality_checks['model_results']['accuracy_range']['max']:.1%}")
                    print(f"    🎯 Target achieved: {quality_checks['model_results']['target_achievement']}/{len(results_df)} stocks")
                else:
                    print(f"  ⚠️ Model results incomplete ({len(results_df)}/{len(self.stock_symbols)} stocks)")
                    self.validation_results['recommendations'].append("Re-run analysis for missing stocks")
                    
            except Exception as e:
                print(f"  ❌ Error reading model results: {e}")
                quality_checks['model_results'] = {'error': str(e)}
        else:
            print("  ❌ Model results file not found")
            self.validation_results['recommendations'].append("Run complete model analysis to generate results")
        
        # Check visualization data directories
        viz_data_dirs = []
        viz_base_dir = 'processed_data/visualization_data'
        
        if os.path.exists(viz_base_dir):
            for symbol in self.stock_symbols:
                symbol_dir = os.path.join(viz_base_dir, symbol)
                if os.path.exists(symbol_dir):
                    viz_data_dirs.append(symbol)
        
        quality_checks['visualization_data'] = {
            'available_stocks': viz_data_dirs,
            'complete': len(viz_data_dirs) == len(self.stock_symbols),
            'missing_stocks': [s for s in self.stock_symbols if s not in viz_data_dirs]
        }
        
        if quality_checks['visualization_data']['complete']:
            print(f"  ✅ Visualization data complete ({len(viz_data_dirs)} stocks)")
        else:
            missing = quality_checks['visualization_data']['missing_stocks']
            print(f"  ⚠️ Missing visualization data for: {missing}")
            self.validation_results['recommendations'].append(f"Generate visualization data for: {', '.join(missing)}")
        
        self.validation_results['data_quality'] = quality_checks
        
        return quality_checks.get('model_results', {}).get('complete', False) and \
               quality_checks.get('visualization_data', {}).get('complete', False)
    
    def validate_visualization_readiness(self):
        """验证可视化准备情况"""
        print("\n🎨 Validating visualization readiness...")
        
        readiness_checks = {
            'pages_ready': {},
            'overall_readiness': 0
        }
        
        # Define required data for each page
        page_requirements = {
            'Project Overview': ['enhanced_analysis_all_stocks_results.csv', 'dataset_overview.json'],
            'Historical Data Explorer': ['stock_data (database)', 'emotion timeseries'],
            'Sentiment Analysis': ['all_stocks_emotion_timeseries.csv', 'sample_news_with_emotions.csv'],
            'Feature Engineering': ['visualization_data/{symbol}/enhanced_features_data.csv'],
            'Model Training': ['visualization_data/{symbol}/model_summary.json'],
            'Model Performance': ['visualization_data/{symbol}/*_predictions.csv'],
            'Case Studies': ['high_emotion_news_samples.csv', 'prediction details']
        }
        
        for page, requirements in page_requirements.items():
            page_ready = True
            missing_items = []
            
            for req in requirements:
                if req == 'stock_data (database)':
                    if not self.validation_results['database_connectivity']:
                        page_ready = False
                        missing_items.append('Database connectivity')
                
                elif '{symbol}' in req:
                    # Check for symbol-specific files
                    missing_symbols = []
                    for symbol in self.stock_symbols:
                        specific_req = req.replace('{symbol}', symbol)
                        if not self._check_file_exists(specific_req):
                            missing_symbols.append(symbol)
                    
                    if missing_symbols:
                        page_ready = False
                        missing_items.append(f"Data for symbols: {', '.join(missing_symbols)}")
                
                else:
                    if not self._check_file_exists(req):
                        page_ready = False
                        missing_items.append(req)
            
            readiness_checks['pages_ready'][page] = {
                'ready': page_ready,
                'missing': missing_items
            }
            
            if page_ready:
                print(f"  ✅ {page}: Ready")
            else:
                print(f"  ⚠️ {page}: Missing - {', '.join(missing_items)}")
        
        # Calculate overall readiness
        ready_pages = sum(1 for status in readiness_checks['pages_ready'].values() if status['ready'])
        total_pages = len(readiness_checks['pages_ready'])
        readiness_percentage = (ready_pages / total_pages) * 100
        
        readiness_checks['overall_readiness'] = readiness_percentage
        
        print(f"\n📊 Overall Visualization Readiness: {readiness_percentage:.0f}% ({ready_pages}/{total_pages} pages ready)")
        
        self.validation_results['visualization_readiness'] = readiness_checks
        
        return readiness_percentage >= 80  # 80% readiness threshold
    
    def _check_file_exists(self, filename):
        """检查文件是否存在（在多个可能的目录中搜索）"""
        search_dirs = [
            'processed_data',
            'processed_data/streamlit_data', 
            'processed_data/visualization_data',
            '.'
        ]
        
        for base_dir in search_dirs:
            full_path = os.path.join(base_dir, filename)
            if os.path.exists(full_path):
                return True
        
        return False
    
    def generate_validation_report(self):
        """生成验证报告"""
        print("\n📋 Generating validation report...")
        
        report = {
            'validation_timestamp': datetime.now().isoformat(),
            'overall_status': 'READY' if all([
                self.validation_results['database_connectivity'],
                self.validation_results.get('files_complete', False),
                self.validation_results.get('data_quality_good', False),
                self.validation_results.get('visualization_ready', False)
            ]) else 'NOT_READY',
            'details': self.validation_results
        }
        
        # Save report
        os.makedirs('processed_data', exist_ok=True)
        with open('processed_data/data_validation_report.json', 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print("✅ Validation report saved to processed_data/data_validation_report.json")
        
        return report
    
    def run_full_validation(self):
        """运行完整的数据验证流程"""
        print("🔍 Starting comprehensive data validation...")
        
        # Run all validation steps
        db_ok = self.validate_database_connectivity()
        files_ok = self.validate_required_files()
        quality_ok = self.validate_data_quality()
        viz_ready = self.validate_visualization_readiness()
        
        # Update validation results
        self.validation_results.update({
            'database_ok': db_ok,
            'files_complete': files_ok,
            'data_quality_good': quality_ok,
            'visualization_ready': viz_ready
        })
        
        # Generate and return report
        report = self.generate_validation_report()
        
        # Print summary
        print("\n" + "=" * 60)
        print("📋 VALIDATION SUMMARY")
        print("=" * 60)
        
        print(f"Database Connectivity: {'✅ PASS' if db_ok else '❌ FAIL'}")
        print(f"Required Files: {'✅ PASS' if files_ok else '❌ FAIL'}")
        print(f"Data Quality: {'✅ PASS' if quality_ok else '❌ FAIL'}")
        print(f"Visualization Readiness: {'✅ PASS' if viz_ready else '❌ FAIL'}")
        
        overall_status = report['overall_status']
        print(f"\n🎯 OVERALL STATUS: {overall_status}")
        
        if self.validation_results['recommendations']:
            print(f"\n💡 RECOMMENDATIONS:")
            for i, rec in enumerate(self.validation_results['recommendations'], 1):
                print(f"  {i}. {rec}")
        
        if overall_status == 'READY':
            print("\n🎉 System is ready for Streamlit visualization development!")
        else:
            print(f"\n⚠️  System needs additional preparation before visualization development.")
        
        return report


def main():
    """主程序入口"""
    validator = DataValidator()
    report = validator.run_full_validation()
    return report


if __name__ == "__main__":
    main()