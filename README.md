# 🧠 Refund Item Classification System (From Model to Production)

## 📌 Project Overview

This project is part of the course:

**CSEBDSMTP01-01 – Project: From Model to Production Environment**

The goal is to design and implement an **end-to-end machine learning system** that automates classification of fashion items using image data to support refund decision processes.

The system demonstrates a full ML lifecycle:

- Data preprocessing
- Model training (PyTorch CNN)
- Batch inference pipeline
- Real-time inference API
- Monitoring and logging
- Containerized deployment (Docker)

---

## 🏗 System Architecture

### 🔵 API Architecture (Real-time inference)

Client → FastAPI → Model Loader → PyTorch CNN → Prediction Response

- Designed for real-time classification
- Stateless inference service
- Model loaded once at startup

---

### 🟣 Batch Architecture (Offline processing)

Returned Images → Storage → Nightly Batch Job → Model → Predictions JSON → Business System

- Processes large volumes of images
- Used for periodic refund analysis
- Outputs structured JSON reports

---

## 📊 Machine Learning Model

- Model: Convolutional Neural Network (CNN)
- Framework: PyTorch
- Dataset: Fashion MNIST

### Performance:
- Test Accuracy: **89.84%**

---

## ⚙️ Technologies Used

- Python
- PyTorch
- FastAPI
- Uvicorn
- Docker
- Pillow

---

## 🚀 How to Run (Docker)

### 1. Build Docker image

```bash
docker build -t fashion-mnist-api .
docker run -p 8000:8000 fashion-mnist-api
```
### 2. Run container

```bash
docker run -p 8000:8000 fashion-mnist-api
```
### 3. Open API

```bash
http://localhost:8000/docs
```

---

## API Endpoints

### Health Check
```
GET /health
```
Response:
```json
{
  "status": "ok"
}
```
### Prediction
```
POST /predict
```
Response:
```json
{
  "prediction": "Ankle boot",
  "confidence": 0.9977,
  "processing_time_sec": 0.032
}
```

### Metrics
```
GET /metrics
```
Response:
```json
{
  "total_requests": 10,
  "success_requests": 9,
  "failed_requests": 1,
  "avg_processing_time_sec": 0.0412
}
```
---
## 📊 Monitoring & Logging
- The system includes lightweight observability:
- Request latency tracking (X-Process-Time)
- Structured logging (prediction events)
- Runtime metrics endpoint (/metrics)
- Error logging (invalid inputs, image parsing failures)
---
## 📁 Project Structure
```
app/                → FastAPI application
training/           → Model training scripts
batch/              → Batch inference pipeline
model/              → Trained model (.pth)
results/            → Prediction outputs
architecture/       → System diagrams
logs/               → Application logs
```
---
## 🧪 Batch Processing
Run offline inference:
```bash
python batch/nightly_batch.py
```
Output:
```bash
python batch/nightly_batch.py
```
---
## 📌 Key Design Decisions
- Model is loaded once at startup for efficiency
- Docker used for reproducibility and deployment
- Separation of real-time API and batch processing
- Lightweight in-memory metrics for monitoring
- Structured logging for observability

---

## 📈 Business Value
This system simulates a real-world refund optimization pipeline:
- Automatically classifies returned items
- Supports operational decision-making
- Reduces manual inspection workload
- Enables analytics via batch processing

## Architecture Diagram
![New_architecture_diagram.png](architecture%2FNew_architecture_diagram.png)

![updated_api_flow.png](architecture%2Fupdated_api_flow.png)

![System_design_overview.png](architecture%2FSystem_design_overview.png)
---

## Conlusion
This project demonstrates an end-to-end ML pipeline including:

- Data preprocessing (Fashion MNIST)
- CNN model training using PyTorch
- Model evaluation
- REST API deployment using FastAPI
- Containerization using Docker
- Logging and inference monitoring

---

## Author

Daniyar Bissekenov
