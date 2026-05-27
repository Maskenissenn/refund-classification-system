from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from PIL import Image
import io
import time

from app.model_loader import predict_image
from app.logger_config import logger


app = FastAPI()

metrics = {
    "total_requests": 0,
    "success_requests": 0,
    "failed_requests": 0,
    "total_processing_time": 0.0
}

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):

    start_time = time.time()

    response = None

    try:
        response = await call_next(request)

        process_time = time.time() - start_time

        metrics["total_requests"] += 1
        metrics["success_requests"] += 1
        metrics["total_processing_time"] += process_time

        response.headers["X-Process-Time"] = str(round(process_time, 4))

        return response

    except Exception:

        process_time = time.time() - start_time

        metrics["total_requests"] += 1
        metrics["failed_requests"] += 1
        metrics["total_processing_time"] += process_time

        raise

@app.get("/metrics")
def get_metrics():

    total = metrics["total_requests"]

    avg_latency = (
        metrics["total_processing_time"] / total
        if total > 0 else 0
    )

    return {
        "total_requests": metrics["total_requests"],
        "success_requests": metrics["success_requests"],
        "failed_requests": metrics["failed_requests"],
        "avg_processing_time_sec": round(avg_latency, 4)
    }

@app.get("/")
def root():
    return {"message": "Fashion MNIST API is running"}

@app.get("/health")
def health():
    return {"status": "ok"}

ALLOWED_TYPES = ["image/png", "image/jpeg"]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in ALLOWED_TYPES:
        logger.warning(f"Invalid file type: {file.content_type}")
        raise HTTPException(status_code=400, detail="Invalid file type")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("L")

    except Exception as e:
        logger.error(f"Image processing failed: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid image file")

    # ─────────────────────────────────────────
    # inference + timing
    # ─────────────────────────────────────────
    start_time = time.time()

    result = predict_image(image)

    processing_time = time.time() - start_time

    # ─────────────────────────────────────────
    # logging
    # ─────────────────────────────────────────
    logger.info({
        "event": "prediction",
        "file": file.filename,
        "class": result["prediction"],
        "confidence": result["confidence"],
        "processing_time_sec": round(processing_time, 4)
    })

    # ─────────────────────────────────────────
    # response
    # ─────────────────────────────────────────
    return {
        **result,
        "processing_time_sec": round(processing_time, 4)
    }