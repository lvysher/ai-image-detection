"""
Flask backend for the AI image detector.

- Serves the static frontend (index.html, JS, CSS).
- Loads the trained Keras model once at startup.
- Exposes POST /predict: accepts an image file, runs the model, returns probability that the image is AI-generated.
"""
import io
import os

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image

# Serve static files (HTML, JS, CSS) from the project root
app = Flask(__name__, static_folder=".", static_url_path="")

# Paths under the project's model/ directory
_MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
_KERAS_PATH = os.path.join(_MODEL_DIR, "model.keras")
_CONFIG_PATH = os.path.join(_MODEL_DIR, "config.json")
_WEIGHTS_PATH = os.path.join(_MODEL_DIR, "model.weights.h5")

# Singleton: load the model once and reuse for every request
_model = None


def get_model():
    """
    Return the loaded model. Loads from disk on first call, then returns the cached instance.

    Tries, in order: model.keras (single file with architecture + weights) > config.json + model.weights.h5.
    """
    global _model
    if _model is not None:
        return _model

    import keras

    if os.path.isfile(_KERAS_PATH):
        _model = keras.models.load_model(_KERAS_PATH)
    elif os.path.isfile(_CONFIG_PATH) and os.path.isfile(_WEIGHTS_PATH):
        model = keras.Sequential(
            [
                keras.layers.InputLayer(shape=(160, 160, 3), name="input_layer_4"),
                keras.layers.Rescaling(1.0 / 255, name="rescaling_6"),
                keras.applications.MobileNetV2(
                    input_shape=(160, 160, 3),
                    include_top=False,
                    weights=None,
                    pooling=None,
                    name="mobilenetv2_1.00_160",
                ),
                keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d"),
                keras.layers.Dropout(0.3, name="dropout"),
                keras.layers.Dense(1, activation="sigmoid", name="dense_2"),
            ]
        )
        model.load_weights(_WEIGHTS_PATH)
        _model = model
    else:
        raise FileNotFoundError(
            "No model found. Add model/model.keras or model/config.json + model/model.weights.h5"
        )
    return _model


# Model was trained on 160x160 RGB images; preprocessing must match training
INPUT_SIZE = 160


def preprocess_image(image_bytes):
    """
    Turn raw uploaded bytes into the array shape the model expects.

    - Decode as RGB and resize to INPUT_SIZE x INPUT_SIZE (model input size).
    - Keep pixel values in 0–255: the model's first layer (Rescaling 1/255) does normalization.
    - Add a batch dimension so shape is (1, height, width, 3).
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((INPUT_SIZE, INPUT_SIZE))  # Pillow default resampling (NEAREST)
    arr = np.array(img, dtype=np.float32)  # 0–255; do not normalize here
    return np.expand_dims(arr, axis=0)


@app.route("/")
def index():
    """Serve the main page."""
    return app.send_static_file("index.html")


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    """Run the model on the uploaded image; return JSON with prob_ai in [0, 1]."""
    if request.method == "OPTIONS":
        return "", 204
    if "image" not in request.files and "file" not in request.files:
        return jsonify({"error": "No image file"}), 400
    file = request.files.get("image") or request.files.get("file")
    if not file or file.filename == "":
        return jsonify({"error": "No image file"}), 400
    try:
        data = file.read()
        x = preprocess_image(data)
        model = get_model()
        out = model.predict(x, verbose=0)
        raw = float(np.squeeze(out)[()])
        # Model was trained with class 0 = AI, class 1 = human; output is P(class 1) = P(human).
        # We display "AI-generated %", so prob_ai = 1 - raw.
        prob_ai = 1.0 - raw
        prob_ai = max(0.0, min(1.0, prob_ai))
        return jsonify({"prob_ai": prob_ai})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# CORS: allow the frontend to call /predict when served from another port or origin (e.g. during dev)
@app.after_request
def cors(response):
    if os.environ.get("FLASK_ENV") == "development" or "Origin" in request.headers:
        response.headers["Access-Control-Allow-Origin"] = request.headers.get("Origin", "*")
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


if __name__ == "__main__":
    print("Loading model...")
    get_model()
    print("Model ready. Starting server at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
