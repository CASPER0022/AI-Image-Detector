import os
import shutil
import joblib
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from core import extract_advanced_features

# Initialize the FastAPI application
app = FastAPI(title="AI Image Detector API")

# We will need CORS enabled so our React frontend can talk to it later
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, this should be restricted to our frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained Random Forest model
try:
    rf_model = joblib.load("rf_model.pkl")
    print("Loaded ML Model successfully!")
except Exception as e:
    print("Warning: Could not load rf_model.pkl.")
    rf_model = None

# Ensure a temporary directory exists for uploads
os.makedirs("temp", exist_ok=True)

# Define our first simple route (endpoint)
@app.get("/")
def read_root():
    """
    Root endpoint to test if the server is running.
    """
    return {"message": "Welcome to the AI Image Detector API"}

@app.post("/api/analyze")
async def analyze_image(file: UploadFile = File(...)):
    """
    Endpoint that accepts an image file, runs it through our AI detection pipeline,
    and returns the classification results.
    """
    # 1. Validate that the file is actually an image
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    # 2. Save the uploaded file temporarily to our disk
    # (Since our core.py currently reads from a file path)
    temp_file_path = f"temp/{file.filename}"
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        if rf_model is None:
            raise HTTPException(status_code=500, detail="ML Model not found. Train it first!")

        # 3. RUN THE NEW ML PIPELINE!
        features = extract_advanced_features(temp_file_path)
        
        # Predict using Random Forest
        # predict_proba returns [[prob_real, prob_ai]]
        probs = rf_model.predict_proba([features])[0]
        prob_ai = probs[1]
        
        is_ai = bool(prob_ai > 0.5)
        confidence = float(max(probs) * 100)
        
        # 4. Return the data as a JSON response
        return {
            "success": True,
            "filename": file.filename,
            "prediction": "AI GENERATED" if is_ai else "REAL PHOTOGRAPH",
            "confidence": round(confidence, 2),
            "variance_ratio": "N/A (Using ML)",
            "threshold_used": "Random Forest ML"
        }
        
    except Exception as e:
        # If anything goes wrong, send a 500 Server Error
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        # 5. Clean up! Delete the temporary file so our server doesn't get clogged.
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

if __name__ == "__main__":
    import uvicorn
    # This block allows us to run the server simply by typing: python main.py
    print("Starting FastAPI server on http://localhost:8000")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
