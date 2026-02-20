import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

# Load trained model
model = load_model("model/fruit_model.h5")

def predict_image(img_path):
    if not os.path.exists(img_path):
        print("Error: Image file not found!")
        return
    
    # Load and preprocess image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        print("Prediction: Rotten")
    else:
        print("Prediction: Fresh")

# Main function
if __name__ == "__main__":
    img_path = input("Enter image path: ")
    predict_image(img_path)