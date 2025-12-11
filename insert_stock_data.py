import os
import pandas as pd
import mysql.connector
from pathlib import Path
from dotenv import load_dotenv

def get_mysql_connection():
    """获取MySQL数据库连接"""
    load_dotenv()
    
    config = {
        'host': os.getenv('DB_HOST', 'localhost'),
        'port': int(os.getenv('DB_PORT', 3306)),
        'database': os.getenv('DB_NAME'),
        'user': os.getenv('DB_USER'),
        'password': os.getenv('DB_PASSWORD'),
        'charset': 'utf8mb4',
        'autocommit': False
    }
    
    conn = mysql.connector.connect(**config)
    return conn

def create_table(conn):
    """创建stock_data表"""
    cursor = conn.cursor()
    
    # 创建stock_data表
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS stock_data (
        id INT PRIMARY KEY AUTO_INCREMENT,
        symbol VARCHAR(10) NOT NULL,
        date DATE NOT NULL,
        open DECIMAL(10,2),
        high DECIMAL(10,2),
        low DECIMAL(10,2),
        close DECIMAL(10,2),
        adj_close DECIMAL(10,2),
        volume BIGINT,
        INDEX idx_symbol_date (symbol, date)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    ''')
    
    conn.commit()
    cursor.close()

def insert_csv_to_database(csv_file_path, symbol, conn):
    """将CSV文件插入到数据库"""
    cursor = conn.cursor()
    
    try:
        # 读取CSV文件
        df = pd.read_csv(csv_file_path)
        
        # 添加股票符号列
        df['symbol'] = symbol
        
        # 重新排列列的顺序
        df = df[['symbol', 'date', 'open', 'high', 'low', 'close', 'adj close', 'volume']]
        
        # 重命名列以匹配数据库表结构
        df.columns = ['symbol', 'date', 'open', 'high', 'low', 'close', 'adj_close', 'volume']
        
        # 准备插入语句
        insert_query = '''
        INSERT INTO stock_data (symbol, date, open, high, low, close, adj_close, volume)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        '''
        
        # 批量插入数据
        data_tuples = [tuple(row) for row in df.values]
        cursor.executemany(insert_query, data_tuples)
        
        # 提交事务
        conn.commit()
        
        print(f"成功插入 {len(df)} 条记录从 {csv_file_path}")
        
    except Exception as e:
        print(f"插入 {csv_file_path} 时出错: {str(e)}")
        conn.rollback()
    finally:
        cursor.close()

def main():
    # 设置路径
    current_dir = Path(__file__).parent
    stock_data_dir = current_dir / "stock_data"
    
    try:
        # 获取MySQL连接
        conn = get_mysql_connection()
        print("成功连接到MySQL数据库")
        
        # 创建表
        create_table(conn)
        print("stock_data表已创建或已存在")
        
        # 获取stock_data文件夹中的所有CSV文件
        csv_files = list(stock_data_dir.glob("*.csv"))
        
        if not csv_files:
            print("在stock_data文件夹中没有找到CSV文件")
            return
        
        print(f"找到 {len(csv_files)} 个CSV文件")
        
        # 处理每个CSV文件
        for csv_file in csv_files:
            # 从文件名提取股票符号
            symbol = csv_file.stem.upper()
            print(f"正在处理 {symbol}...")
            
            insert_csv_to_database(csv_file, symbol, conn)
        
        print("所有CSV文件已成功插入到MySQL数据库中")
        
    except mysql.connector.Error as err:
        print(f"数据库连接错误: {err}")
        
    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        
    finally:
        # 关闭数据库连接
        if 'conn' in locals() and conn.is_connected():
            conn.close()
            print("数据库连接已关闭")

if __name__ == "__main__":
    main()