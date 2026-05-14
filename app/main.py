from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io

from app.model_loader import predict_image


app = FastAPI()


@app.get("/")
def root():
    return {"message": "Fashion MNIST API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image = Image.open(io.BytesIO(image_bytes))

    result = predict_image(image)

    return result