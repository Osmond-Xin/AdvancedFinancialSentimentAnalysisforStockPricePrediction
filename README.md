# Advanced Financial Sentiment Analysis for Stock Price Prediction

**A Data Analytics Capstone Project**  
*University of Niagara Falls Canada - Master of Data Analytics*

---

## 📖 Project Overview

This project represents a comprehensive, end-to-end data analytics system designed to predict short-term stock price movements by synthesizing quantitative market data with qualitative news sentiment. 

As an independent academic initiative, this system demonstrates the application of advanced **Natural Language Processing (NLP)**, **Ensemble Machine Learning**, and **Full-Stack Data Engineering** to solve complex financial forecasting challenges. It specifically targets six major tech stocks (NVDA, TSLA, AAPL, MSFT, GOOG, AMZN) and achieves a predictive accuracy of over **60%** for NVDA.

## 🚀 Dashboard Showcase

The project features a fully interactive Streamlit dashboard that allows users to explore data, visualize sentiment trends, and analyze model performance.

### 1. System Overview
A high-level view of the project's purpose and capabilities.
![System Overview](screenshots/Advanced%20Financial%20Sentiment%20Analysis%20System.png)

### 2. Historical Data Explorer
Interactive charts allowing deep dives into stock price history overlaid with technical indicators.
![Historical Data Explorer](screenshots/Historical%20Data%20Explorer%20-%20NVDA.png)

### 3. Sentiment Analysis Engine
Visualizing the results of the 7-dimensional emotion analysis (Joy, Fear, Anger, etc.) derived from financial news.
![Sentiment Analysis Review](screenshots/Sentiment%20Analysis%20Review%20.png)

### 4. Feature Engineering
Showcasing the complex feature set used for modeling, including technical indicators and emotional geometry.
![Feature Engineering](screenshots/Feature%20Engineering.png)

### 5. Model Performance
Detailed metrics and validation results for the ensemble models.
![Model Performance](screenshots/Model%20Performance%20Deep-dive%20Analysis%20.png)

---

## 🛠 Features & Capabilities

*   **Multi-dimensional Sentiment Analysis**: Utilizes a **DistilRoBERTa** based model to extract a 7-dimensional sentiment vector (anger, disgust, fear, joy, neutral, sadness, surprise) from financial news, going beyond simple positive/negative classification.
*   **Complex Feature Engineering**: Generates over 50 technical indicators (RSI, MACD, Bollinger Bands) and novel "emotional geometry" features (Sentiment Entropy, Euclidean Distance of Emotion Vectors).
*   **Ensemble Modeling**: Combines the strengths of **XGBoost**, **LightGBM**, and **Deep Neural Networks (MLP)** using a soft-voting ensemble strategy.
*   **Rigorous Validation**: distinct training/testing splits with time-series cross-validation to prevent look-ahead bias and ensure academic rigor.
*   **Scalable Architecture**: efficiently handles large datasets (23GB+ raw news) using chunking and MySQL database storage.

## 🏗 System Architecture

The system follows a modular data pipeline architecture:

```mermaid
graph TD
    A[Raw Data Source] -->|23GB CSV| B(Data Splitter & Cleaner)
    B --> C{MySQL Database}
    C --> D[Sentiment Analysis Engine]
    C --> E[Technical Indicator Calculation]
    D -->|7-Dim Vectors| F[Feature Engineering]
    E -->|RSI, MACD, etc.| F
    F --> G[Ensemble Model Training]
    G -->|Predictions| H[Evaluation & Metrics]
    H --> I[Streamlit Dashboard]
```

### Technology Stack
*   **Language**: Python 3.10+
*   **Machine Learning**: XGBoost, LightGBM, TensorFlow/Keras, Scikit-learn
*   **NLP**: Hugging Face Transformers (DistilRoBERTa)
*   **Database**: MySQL
*   **Visualization**: Streamlit, Plotly
*   **Data Processing**: Pandas, NumPy

---

## 💻 Installation & Usage

### Prerequisites
*   Python 3.10+
*   MySQL Server

### 1. Database Setup
Create the schema in your local MySQL instance:
```sql
create schema financial_stock collate utf8mb4_general_ci;
```
Import the provided SQL dumps (`sql/financial_news_symbol.sql` and `sql/stock_data.sql`) to populate the tables.

### 2. Environment Configuration
Create a `.env` file in the root directory:
```env
DB_USER=your_mysql_username
DB_PASSWORD=your_mysql_password
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Dashboard
Launch the interactive visualization platform:
```bash
streamlit run streamlit_app.py
```

---

## 📂 Project Structure

| File | Description |
|------|-------------|
| `advanced_predictor.py` | Core ensemble model training and prediction engine. |
| `emotion_analyzer.py` | NLP module using DistilRoBERTa for 7-dim emotion extraction. |
| `emotion_geometry.py` | Calculates geometric features (distance, entropy) from emotion vectors. |
| `data_extraction_for_visualization.py` | ETL script to prepare database content for the dashboard. |
| `streamlit_app.py` | Main entry point for the web application. |
| `complete_academic_financial_project_clean.ipynb` | Jupyter notebook documenting the full research workflow. |

---

*Created by **Xin** for the Master of Data Analytics program.*