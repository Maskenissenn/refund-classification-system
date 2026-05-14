# Refund Item Classification System

## Project Overview

This project was developed for the course:

**CSEBDSMTP01 – Project: From Model to Production**

The goal of the project is to build a machine learning system that automatically classifies returned fashion items based on images. The system includes:

* Image classification model
* REST API service
* Batch prediction pipeline
* Production-oriented architecture

---

## Dataset

The project uses the Fashion MNIST dataset.

Dataset source:
https://github.com/zalandoresearch/fashion-mnist

---

## Model

A simple Convolutional Neural Network (CNN) was implemented using PyTorch.

Final model accuracy:

* Test Accuracy: 89.84%

---

## Technologies Used

* Python
* PyTorch
* FastAPI
* Uvicorn
* Pillow

---

## Project Structure

```text
app/                -> REST API service
training/           -> model training scripts
batch/              -> nightly batch processing
model/              -> saved trained model
sample_images/      -> test images
architecture/       -> system diagrams
```

---

## Running the API

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn app.main:app
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

---

## Batch Processing

To run nightly batch predictions:

```bash
python batch/nightly_batch.py
```

Prediction results will be stored in:

```text
results/predictions.json
```

---

## API Endpoint

### POST /predict

Upload an image and receive:

* predicted class
* confidence score

---

## Architecture Diagram
![Architecture_diagram.png](architecture%2FArchitecture_diagram.png)

![API_flow_diagram.png](architecture%2FAPI_flow_diagram.png)

---

## Author

Daniyar Bissekenov
