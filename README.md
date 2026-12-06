# 📈 Store Item Demand Forecasting Using Deep Learning

A deep learning-based time series forecasting application that predicts future retail sales using a **Conv1D + GRU hybrid neural network**. The project analyzes historical sales patterns across multiple stores and products to generate demand forecasts through an interactive Streamlit application.

\<p align="center">   \<a href="[https://timeseriesforecastingdeeplearning-wkk6ezxq2l8nj54ufxapvy.streamlit.app/](https://timeseriesforecastingdeeplearning-wkk6ezxq2l8nj54ufxapvy.streamlit.app/)">     \<img src="[https://img.shields.io/badge/Live%20Demo-Streamlit-red?style=for-the-badge&logo=streamlit](https://img.shields.io/badge/Live%20Demo-Streamlit-red?style=for-the-badge\&logo=streamlit)" alt="Live Demo">   \</a>   \<a href="[https://github.com/surya999610/time_series_forecasting_deep_learning](https://github.com/surya999610/time_series_forecasting_deep_learning)">     \<img src="[https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github](https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge\&logo=github)" alt="GitHub">   \</a> \</p>

---

## 🚀 Live Application

**Try the deployed application here:**

🔗 [Store Item Demand Forecasting – Live Demo](https://timeseriesforecastingdeeplearning-wkk6ezxq2l8nj54ufxapvy.streamlit.app/)

The application allows users to select a store and product, generate future sales predictions, upload custom retail sales data, and explore forecast results interactively.

---

## 📌 Project Overview

Accurate demand forecasting is important for retail businesses because it helps with inventory management, stock planning, supply chain optimization, and business decision-making.

This project uses historical daily sales data to predict future product demand across multiple retail stores.

Instead of training separate models for every store-product combination, this project uses a **Global Multi-Series Learning Approach**, where a single deep learning model learns patterns from all store-item combinations.

The hybrid architecture combines:

- **Conv1D (1D Convolutional Neural Network):** Extracts short-term patterns and local trends from historical sales sequences.
- **GRU (Gated Recurrent Unit):** Learns sequential dependencies and temporal relationships in time series data.

The trained model is integrated into a Streamlit web application for interactive forecasting.

## 🎯 Project Objectives

- Analyze historical retail sales data.
- Understand time-dependent sales patterns and seasonal trends.
- Apply time series feature engineering.
- Build a hybrid Conv1D + GRU deep learning model.
- Forecast future demand for multiple store-item combinations.
- Evaluate forecasting performance using MAE and MAPE.
- Deploy the trained model using Streamlit.
- Allow users to upload custom CSV datasets for forecasting.

---

## 📂 Dataset Description

The project uses the **Store Item Demand Forecasting dataset**, which contains historical sales information for multiple stores and products.
                             |

### Training Dataset

| Attribute               | Details                  |
| ----------------------- | ------------------------ |
| Total Records           | 913,000                  |
| Features                | 4                        |
| Date Range              | 2013-01-01 to 2017-12-31 |
| Number of Stores        | 10                       |
| Number of Items         | 50                       |
| Store-Item Combinations | 500                      |

### Dataset Features

| Feature | Description                               |
| ------- | ----------------------------------------- |
| `date`  | Date of the recorded sales.               |
| `store` | Unique store identifier.                  |
| `item`  | Unique product identifier.                |
| `sales` | Number of units sold on a particular day. |

The dataset contains five years of daily sales records, allowing the model to learn recurring patterns, weekly trends, seasonal variations, and differences between stores and products.

---

## 🛠️ Technology Stack

| Category                    | Technologies              |
| --------------------------- | ------------------------- |
| Programming Language        | Python                    |
| Deep Learning               | TensorFlow, Keras         |
| Neural Network Architecture | Conv1D, GRU               |
| Data Processing             | Pandas, NumPy             |
| Data Preprocessing          | Scikit-learn              |
| Data Visualization          | Streamlit Charts          |
| Model Serialization         | Joblib, Keras             |
| Web Application             | Streamlit                 |
| Deployment                  | Streamlit Community Cloud |
| Version Control             | Git, GitHub               |

---

## ⚙️ Project Workflow

The complete project follows these steps:

### 1. Data Loading and Exploration

- Load training and testing datasets using Pandas.
- Convert the date column into datetime format.
- Examine missing values, duplicate records, and data distribution.
- Sort records by store, item, and date.
- Explore sales trends and patterns.

### 2. Feature Engineering

Extract meaningful information from the date column.

Calendar features include:

- Day of the week.
- Month of the year.
- Cyclical day-of-week encoding.
- Cyclical month encoding.

Cyclical encoding uses sine and cosine transformations to represent repeating calendar patterns.

For example, December and January are treated as neighboring months rather than completely unrelated values.

### 3. Data Scaling

Apply `MinMaxScaler` to normalize the input features.

The model uses seven input features:

1. Sales
2. Store
3. Item
4. Day-of-week sine
5. Day-of-week cosine
6. Month sine
7. Month cosine

A separate scaler is maintained for sales values so that predictions can be converted back into their original sales units.

### 4. Sliding Window Generation

Time series data is transformed into supervised learning samples using a sliding-window approach.

| Parameter        |   Value |
| ---------------- | ------: |
| Lookback Window  | 60 days |
| Forecast Horizon | 90 days |
| Window Step      | 30 days |
| Input Features   |       7 |

The model uses the previous 60 days of information to predict sales for the next 90 days.

**Training data shapes:**

| Dataset             | Shape            |
| ------------------- | ---------------- |
| Training Input (X)  | `(28000, 60, 7)` |
| Training Target (y) | `(28000, 90)`    |
| Test Input          | `(500, 60, 7)`   |

### 5. Deep Learning Model Architecture

The project uses a hybrid **Conv1D + GRU architecture**.

**Model Architecture:**

```text
Input Layer (60 Days × 7 Features)
              |
              v
      Conv1D Layer
      Filters = 64
      Kernel Size = 3
              |
              v
        GRU Layer
        Units = 128
              |
              v
       Dropout Layer
        Rate = 0.2
              |
              v
        Dense Layer
        Units = 128
              |
              v
        Output Layer
        Units = 90
              |
              v
    90-Day Sales Forecast
```

**How the architecture works:**

- **Conv1D:** Extracts local patterns from short sequences of historical sales.
- **GRU:** Learns temporal dependencies and sequential relationships.
- **Dropout:** Helps reduce overfitting during training.
- **Dense Layer:** Learns additional combinations of extracted features.
- **Output Layer:** Generates 90 future sales predictions simultaneously.

### 6. Model Training

The model is trained using the following configuration:

| Parameter        | Configuration |
| ---------------- | ------------- |
| Architecture     | Conv1D + GRU  |
| Conv1D Filters   | 64            |
| Kernel Size      | 3             |
| GRU Units        | 128           |
| Dropout          | 0.2           |
| Dense Units      | 128           |
| Output Neurons   | 90            |
| Optimizer        | Adam          |
| Loss Function    | Huber Loss    |
| Validation Split | 10%           |
| Early Stopping   | Patience = 5  |

Early stopping helps prevent unnecessary training when validation performance stops improving.

### 7. Forecast Generation

After training:

1. Load the trained model and preprocessing artifacts.
2. Prepare the most recent 60 days of historical sales data.
3. Apply the same feature engineering and scaling steps.
4. Generate future sales predictions.
5. Apply inverse scaling to convert predictions into actual sales units.
6. Clip negative predictions to zero.
7. Generate daily forecasts for the selected store and product.

### 8. Streamlit Deployment

The trained model is integrated into an interactive Streamlit application.

Users can select a store and product, choose a forecasting period, upload custom CSV data, and view predicted sales.

---

## 📊 Model Performance

The deployed application reports the following validation metrics:

| Evaluation Metric |     Result |
| ----------------- | ---------: |
| Validation MAPE   |     13.33% |
| Validation MAE    | 5.84 units |

**Metric Explanation:**

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted sales, in units.
- **MAPE (Mean Absolute Percentage Error):** Measures forecasting error as a percentage of actual sales.

These metrics provide an indication of the model's forecasting performance on validation data.

---

## 🌐 Streamlit Application Features

The deployed application provides the following functionality:

### 1. Store Selection

Choose a store from the available 10 stores.

### 2. Product Selection

Select one of the 50 available product SKUs.

### 3. Forecast Horizon

Choose a forecasting period between 7 and 90 days.

### 4. Custom CSV Upload

Upload your own retail sales dataset to generate forecasts.

Required columns:

| Column  | Requirement |
| ------- | ----------- |
| `date`  | Required    |
| `sales` | Required    |
| `store` | Optional    |
| `item`  | Optional    |

The application requires at least 60 days of historical records for the selected store-item series.

**Important:** The pretrained model is designed for daily retail sales within a similar scale to its training data (approximately 0–250 units per day). Datasets with significantly different sales scales or different domains require model retraining.

### 5. Interactive Forecast Results

The application displays:

- Total forecasted demand.
- Average daily sales.
- Peak predicted sales.
- Daily sales forecast chart.
- Detailed prediction table.

---

## 📁 Repository Structure

```text
time_series_forecasting_deep_learning/
│
├── app.py
│
├── retail_forecaster.keras
│
├── forecast_artifacts.pkl
│
├── requirements.txt
│
└── README.md
```

| File                      | Description                                                        |
| ------------------------- | ------------------------------------------------------------------ |
| `app.py`                  | Streamlit application containing forecasting and prediction logic. |
| `retail_forecaster.keras` | Saved Conv1D + GRU deep learning model.                            |
| `forecast_artifacts.pkl`  | Saved preprocessing artifacts, scalers, and forecasting inputs.    |
| `requirements.txt`        | Required Python libraries.                                         |
| `README.md`               | Project documentation.                                             |

---

## 💻 Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/surya999610/time_series_forecasting_deep_learning.git
```

### 2. Navigate to the Project Directory

```bash
cd time_series_forecasting_deep_learning
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📦 Requirements

The project uses the following Python libraries:

```text
streamlit
tensorflow
scikit-learn
pandas
numpy
joblib
```

These dependencies are also listed in `requirements.txt`.

---

## 💡 Key Highlights

- Built a hybrid Conv1D + GRU architecture for time series forecasting.
- Implemented global multi-series learning across 500 store-item combinations.
- Used cyclical calendar feature engineering to capture repeating temporal patterns.
- Applied sliding-window techniques for multi-step forecasting.
- Generated 90-day forecasts using historical sales data.
- Achieved a validation MAE of 5.84 units and MAPE of 13.33%, as reported by the deployed application.
- Developed and deployed an interactive Streamlit forecasting application.
- Added support for custom CSV uploads and configurable forecast horizons.

---

## 🔮 Future Improvements

- Experiment with LSTM, Transformer, and attention-based forecasting architectures.
- Add more detailed actual-versus-predicted visualizations.
- Implement confidence intervals for forecast uncertainty.
- Improve support for datasets with different sales scales.
- Add automated model retraining for new datasets.
- Compare multiple forecasting models using consistent evaluation metrics.

---

## 👨‍💻 Author

**Surya Gautam**

Data Science | Machine Learning | Deep Learning | Data Analytics

- GitHub: [surya999610](https://github.com/surya999610)
- LinkedIn: [Surya Gautam](https://www.linkedin.com/in/surya-gautam-03bba6286/)


