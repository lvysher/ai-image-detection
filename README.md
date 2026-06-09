# AI Image Detector

Web app that classifies images as **AI-generated** or **human-made**, with confidence percentages. Uses a Flask backend that runs the Keras model on the server.

## Prerequisites

- **Model:** Put the model in one of these forms:
  - `model/model.keras` (single file: architecture + weights), or
  - `model/config.json` + `model/model.weights.h5` (architecture in JSON, weights in HDF5).

The app loads the model on startup from whichever of these is present.

## 1. Install and run (Flask backend)

```bash
py -m pip install -r requirements.txt
py app.py
```

Then open **http://127.0.0.1:5000** in your browser. The backend loads the model once and serves the frontend; use “Choose image” and “Analyze” to get results.

## 2. Use the app

1. Click **Choose image** and select an image file.
2. Click **Analyze**.
3. The page shows **AI-generated: X%** and **Human: (100−X)%**, and a label (“Likely AI-generated” or “Likely human”).

The model expects 160×160 RGB images; the server resizes and normalizes uploads automatically.

## 3. Deploy

Run the Flask app on your host (e.g. Railway, Render, Fly.io). Set `FLASK_ENV=production` and use a production WSGI server (e.g. gunicorn: `gunicorn -w 1 -b 0.0.0.0:5000 app:app`). The app serves the static files and the `/predict` API from the same origin.
