from pathlib import Path
from PIL import Image
import json

from app.model_loader import predict_image


# Paths
INPUT_DIR = Path("../incoming_images")
OUTPUT_FILE = Path("../results/predictions.json")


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

        print(f"Processed: {image_path.name}")

    except Exception as e:
        print(f"Error processing {image_path.name}: {e}")


# Save results
with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=4)


print("Batch prediction completed!")