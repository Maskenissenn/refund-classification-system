from pathlib import Path
from PIL import Image
import json

from app.model_loader import predict_image
from app.logger_config import logger

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "incoming_images"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "predictions.json"


results = []

# Process all images
for image_path in INPUT_DIR.glob("*"):

    try:
        image = Image.open(image_path)

        prediction = predict_image(image)

        result = {
            "file": image_path.name,
            "prediction": prediction["prediction"],
            "confidence": prediction["confidence"]
        }

        results.append(result)

        logger.info(
            f"Batch processed | File: {image_path.name} | "
            f"Prediction: {prediction['prediction']} | "
            f"Confidence: {prediction['confidence']}"
        )

    except Exception as e:
        logger.error(
            f"Error processing {image_path.name}: {e}"
        )


# Save results
with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=4)


print("Batch prediction completed!")