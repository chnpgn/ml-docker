# ML Docker Iris Classifier

This repository contains a demo machine learning deployment using FastAPI and Docker. It includes a trained `RandomForestClassifier` for the Iris dataset, a FastAPI server in `app/server.py`, and a notebook for training the model.

## Contents

- `app/server.py` - FastAPI application that loads the trained model and exposes prediction endpoints.
- `app/random_forest_iris_model.joblib` - Saved scikit-learn model artifact.
- `Dockerfile` - Docker configuration for building and running the ML service.
- `requirements.txt` - Python dependencies for the application.
- `ml.ipynb` - Notebook used to train and save the Iris classifier.

## Prerequisites

- Python 3.11+ for local development
- Docker installed to build and run the container

## Local setup

1. Create and activate a Python virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the FastAPI app:

```bash
uvicorn app.server:app --reload --host 0.0.0.0 --port 8000
```

4. Open the API docs:

- http://127.0.0.1:8000/docs

## Docker setup

Build the image:

```bash
docker build -t ml-docker .
```

Run the container:

```bash
docker run -p 8000:8000 ml-docker
```

The API will be available at `http://localhost:8000`.

## API Endpoints

- `GET /` - Returns a welcome message.
- `GET /predict` - Predicts the Iris class from supplied features.

### Example request

```bash
curl -X GET "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"features\": [5.1, 3.5, 1.4, 0.2]}"
```

### Example response

```json
{
  "predicted_class": "setosa"
}
```

## Notes

- The prediction endpoint expects JSON data with a `features` array of 4 numeric values.
- The notebook `ml.ipynb` can be used to retrain or inspect the Iris model.
- The Docker image installs dependencies from `requirements.txt` and starts the FastAPI server on port `8000`.
