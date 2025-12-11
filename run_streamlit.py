#!/usr/bin/env python3
"""
Streamlit App Launcher
启动Streamlit应用的脚本
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """安装所需的依赖包"""
    print("🔧 检查并安装依赖包...")
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("✅ 依赖包安装完成")
    except subprocess.CalledProcessError as e:
        print(f"❌ 依赖包安装失败: {e}")
        return False
    
    return True

def check_data_files():
    """检查必要的数据文件是否存在"""
    print("🔍 检查数据文件...")
    
    required_files = [
        "processed_data/enhanced_analysis_all_stocks_results.csv",
        "processed_data/streamlit_data/dashboard_summary.json",
        "processed_data/streamlit_data/all_stocks_emotion_timeseries.csv",
        "processed_data/visualization_data/NVDA/model_summary.json"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print("⚠️ 缺少以下数据文件:")
        for file in missing_files:
            print(f"   - {file}")
        print("\n💡 请先运行数据准备脚本:")
        print("   python data_extraction_for_visualization.py")
        return False
    
    print("✅ 所有必要数据文件都存在")
    return True

def run_streamlit():
    """启动Streamlit应用"""
    print("🚀 启动Streamlit应用...")
    
    try:
        # 设置环境变量
        os.environ['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'
        
        # 启动streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "localhost",
            "--theme.base", "light"
        ])
        
    except KeyboardInterrupt:
        print("\n👋 Streamlit应用已停止")
    except Exception as e:
        print(f"❌ Streamlit启动失败: {e}")

def main():
    """主函数"""
    print("🎯 高级金融情感分析 - Streamlit可视化应用")
    print("=" * 60)
    
    # 检查当前目录
    if not os.path.exists("streamlit_app.py"):
        print("❌ 请在包含streamlit_app.py的目录中运行此脚本")
        return
    
    # 安装依赖
    if not install_requirements():
        return
    
    # 检查数据文件
    if not check_data_files():
        return
    
    print("\n🎉 准备就绪! 即将启动Streamlit应用...")
    print("📱 应用将在浏览器中自动打开: http://localhost:8501")
    print("🛑 按 Ctrl+C 停止应用\n")
    
    # 启动应用
    run_streamlit()

if __name__ == "__main__":
    main()