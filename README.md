🎮 End-to-End Xbox Game Sales Forecasting System using Machine Learning & Time-Series Analysis

📌 Project Overview
Accurate sales forecasting is crucial for game publishers to plan marketing strategies, regional launches, and revenue expectations. This project presents an end-to-end machine learning system that predicts global Xbox game sales using historical video game data. The solution covers the complete ML lifecycle — from data preprocessing and feature engineering to model training and deployment via a web application.

🎯 Objectives
* Predict Global Sales (in millions) for Xbox games
* Analyze sales trends across genres, publishers, and years
* Build a deployable ML model suitable for real-world usage
* Demonstrate industry-level ML & software engineering practices

🗂 Dataset Information
* Dataset Name: Video Game Sales Dataset
* Source: Public video game sales records
* Platforms Used: Xbox (X360, XB)
* Target Variable: Global_Sales

Key Features
Feature	Description
Platform	Xbox platform
Year	Release year
Genre	Game genre
Publisher	Game publisher
NA_Sales	North America sales
EU_Sales	Europe sales
JP_Sales	Japan sales
Other_Sales	Rest of world
Global_Sales	Total worldwide sales

🧠 Machine Learning Pipeline

1️⃣ Data Cleaning
* Filtered dataset for Xbox platforms
* Removed missing values
* Converted year to integer format
* Dropped non-informative columns

2️⃣ Exploratory Data Analysis (EDA)
* Genre-wise sales distribution
* Publisher dominance analysis
* Yearly global sales trends

3️⃣ Feature Engineering
* Average sales by publisher
* Average sales by genre
* Years since release

4️⃣ Model Training
Multiple regression models were evaluated:
* Linear Regression
* Random Forest Regressor
* XGBoost Regressor

Final Model: Random Forest Regressor (best performance)

📊 Model Performance
Metric	Score
RMSE	Low error indicating accurate predictions
R² Score	Strong explanatory power
The model generalizes well on unseen data and is suitable for production inference.

🌐 Web Application

A Streamlit-based web app allows users to:
* Select game attributes (genre, publisher, year)
* Predict expected global sales
* Interact with the trained ML model in real time
📌 This demonstrates deployment readiness and ML inference skills.

🧩 Project Structure

xbox-sales-prediction/
│
├── app/
│   └── app.py
├── data/
│   └── vgsales.csv
├── models/
│   └── rf_xbox_sales_model.pkl
├── notebooks/
│   └── xbox_sales_eda_and_modeling.ipynb
├── requirements.txt
└── README.md

🛠 Tech Stack
* Programming: Python
* Data Analysis: Pandas, NumPy
* Machine Learning: Scikit-learn, XGBoost
* Visualization: Matplotlib, Seaborn
* Deployment: Streamlit
* Version Control: Git & GitHub

⚠️ Limitations
* Marketing spend and user review data not available
* Cold-start problem for new publishers
* Dataset biased toward North American market
These limitations reflect real-world challenges and provide scope for future improvements.

🚀 Future Enhancements
* Time-series forecasting (ARIMA / Prophet)
* Integration of review scores & ratings
* Regional sales prediction models
* Docker-based deployment
* CI/CD pipeline for model updates

🌍 Why This Project Matters
This project demonstrates:
* Business-focused ML problem solving
* End-to-end system design
* Deployment and inference capability
* Readiness for remote ML / Data Science roles

👨‍💻 Author
Parangat Thakur
M.E. Computer Science (AI / ML)
Open to remote Machine Learning opportunities

## 🔗 Live Demo
👉 https://xbox360mcx.streamlit.app
