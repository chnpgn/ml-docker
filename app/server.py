"""This module defines a FastAPI server that serves a machine 
learning model for classifying Iris flowers.
The server loads a pre-trained Random Forest model and provides an 
endpoint for making predictions based on input"""
from fastapi import FastAPI
import joblib
import numpy as np

model = joblib.load('app/random_forest_iris_model.joblib')

class_names = ['setosa', 'versicolor', 'virginica']

app = FastAPI()


@app.get('/')
def read_root(): 
    """Return a welcome message for the Iris Classifier API."""
    return {"message": "Welcome to the Iris Classifier API!"}


@app.post('/predict')
def predict(data: dict):
    """
     Predict the Iris class from input features.
    
    Args: 
        data (dict): A dictionary containing the features of the Iris flower.
        e.g., {"features": [5.1, 3.5, 1.4, 0.2]}

    Returns:
        dict: A dictionary containing the predicted class name.
    """
    # Create a feature array
    features = np.array(data['features']).reshape(1, -1)

    # Make a prediction
    prediction = model.predict(features)
    class_name = class_names[prediction[0]]
    return {"predicted_class": class_name}
