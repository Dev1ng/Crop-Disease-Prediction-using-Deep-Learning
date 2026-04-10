# FastAPI for creating the web application.
# File and UploadFile for handling file uploads.
# CORSMiddleware for handling Cross-Origin Resource Sharing (CORS).
# uvicorn for running the ASGI server.
# numpy for numerical operations.
# BytesIO and Image from PIL for image processing.
# tensorflow for machine learning model operations.
from fastapi import FastAPI, File, UploadFile 
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf # loading saved model

app = FastAPI() # 

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins




    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = tf.keras.models.load_model("C:/Django/newPlant.h5")
CLASS_NAMES = ['AppleApple_scab', 'AppleBlack_rot', 'AppleCedar_apple_rust', 'Applehealthy', 'Blueberryhealthy', 'Cherry_(including_sour)Powdery_mildew', 'Cherry_(including_sour)healthy', 'Corn_(maize)Cercospora_leaf_spot Gray_leaf_spot',
      'Corn_(maize)Common_rust', 'Corn(maize)Northern_Leaf_Blight', 'Corn_(maize)healthy',
      'GrapeBlack_rot', 'GrapeEsca_(Black_Measles)', 'GrapeLeaf_blight_(Isariopsis_Leaf_Spot)',
      'Grapehealthy', 'OrangeHaunglongbing_(Citrus_greening)', 'PeachBacterial_spot', 'Peachhealthy',
      'Pepper,_bell_Bacterial_spot', 'Pepper,bellhealthy', 'PotatoEarly_blight', 'PotatoLate_blight',
      'Potatohealthy', 'Raspberryhealthy', 'Soybeanhealthy', 'SquashPowdery_mildew', 'StrawberryLeaf_scorch',
      'Strawberryhealthy', 'TomatoBacterial_spot', 'TomatoEarly_blight', 'TomatoLate_blight',
      'TomatoLeaf_Mold', 'TomatoSeptoria_leaf_spot', 'TomatoSpider_mites Two-spotted_spider_mite',
      'TomatoTarget_Spot', 'TomatoTomato_Yellow_Leaf_Curl_Virus', 'TomatoTomato_mosaic_virus','Tomatohealthy']
@app.get("/hello")
async def hello():
    return "welcome to me"
def read_file_as_image(data) -> np.ndarray:
    image = np.array(Image.open(BytesIO(data)))
    return image
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image = read_file_as_image(await file.read())
        image = tf.image.resize(image, [256, 256])  # Resize to match training input size
        img_batch = np.expand_dims(image, 0)  # Add batch dimension
        img_batch = img_batch / 255.0  # Normalize the image
        prediction = MODEL.predict(img_batch)
        predicted_class = CLASS_NAMES[np.argmax(prediction[0])]
        confidence = np.max(prediction[0])
        print("Raw Predictions:", prediction[0])  # Debugging output
        return {
            'class': predicted_class,
            'confidence': float(confidence)
        }
    except Exception as e:
        print(f"Prediction error: {e}")
        return {
            'class': 'Error',
            'confidence': 0.0
        }
if __name__ == "__main__":
    
    uvicorn.run(app, host='localhost', port=8000)