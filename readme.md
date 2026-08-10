# 🏠 House Price MLOps Capstone

An end-to-end MLOps pipeline that demonstrates the complete machine learning lifecycle—from model training to deployment.

## 🚀 Project Overview

This project builds a regression model using the California Housing dataset and automates the complete MLOps workflow.

### Tech Stack

- **Model:** California Housing Regression (scikit-learn)
- **Experiment Tracking:** MLflow on DagsHub
- **API:** FastAPI
- **Frontend:** Streamlit
- **Containerization:** Docker & Docker Compose
- **CI/CD:** GitHub Actions
- **Deployment:**
  - Render (FastAPI)
  - Streamlit Community Cloud (Frontend)

## 📌 Features

- Data loading and preprocessing
- Exploratory Data Analysis (EDA)
- Model training with multiple algorithms
- MLflow experiment tracking
- Automatic best-model selection
- Model registration
- FastAPI prediction service
- Interactive Streamlit dashboard
- Unit and integration testing using Pytest
- Dockerized deployment
- GitHub Actions CI/CD pipeline

## 📂 Project Structure

```text
house-price-mlops/
│
├── api/                    # FastAPI backend
├── app/                    # Streamlit frontend
├── src/                    # Training pipeline
├── tests/                  # Unit & integration tests
├── models/                 # Saved model
├── data/                   # Dataset
├── Dockerfile
├── Dockerfile.streamlit
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## ▶️ Running the Project

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd house-price-mlops
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux/macOS

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python src/train.py
```

### 5. Register the best model

```bash
python src/register_model.py
```

### 6. Start the FastAPI server

```bash
uvicorn api.main:app --reload
```

### 7. Launch Streamlit

```bash
streamlit run app/streamlit_app.py
```

## 🧪 Running Tests

```bash
pytest
```

## 🐳 Docker

Build and run the complete application:

```bash
docker compose up --build
```

## 🌐 Live Demo

**API:** _Add your Render URL here_

**Streamlit UI:** _Add your Streamlit Cloud URL here_

**MLflow Dashboard:** _Add your DagsHub MLflow URL here_

## 📈 Future Improvements

- Model monitoring
- Data drift detection
- Automated retraining
- Kubernetes deployment
- Prometheus & Grafana monitoring

## 👨‍💻 Author

**Nitesh Reddy**

Computer Science Engineering Student

Keshav Memorial College of Engineering

Hyderabad, India