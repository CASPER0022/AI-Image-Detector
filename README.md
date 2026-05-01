# AI Image Authenticity Detector

A Full-Stack Machine Learning project that detects AI-generated images vs. real photographs using an advanced Hybrid Machine Learning approach.

## 🚀 Architecture
- **Frontend**: React + Vite + Tailwind CSS (Glassmorphism design)
- **Backend**: FastAPI + Uvicorn (Python)
- **Machine Learning Engine**: Random Forest Classifier trained on high-dimensional feature vectors.

## 🧠 How it Works
Unlike traditional simple thresholds, this model extracts a powerful 12-dimensional feature array using mathematical signal processing:
1. **Spatial Gradient Statistics**: Uses Sobel operators to find the Mean and Standard Deviation of horizontal (Gx) and vertical (Gy) gradients.
2. **Gradient Skewness & Kurtosis**: Measures anomalies in the distribution of the gradient field.
3. **Edge Density**: Uses the Canny edge detector.
4. **Frequency Domain (FFT)**: Extracts the High-Frequency Energy Ratio to catch diffusion model artifacts.
5. **Texture (LBP)**: Uses Local Binary Patterns to analyze micro-textures.
6. **Chrominance Variance**: Measures anomalies in the YCbCr color space.

## 🛠 Setup

### Backend
```bash
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```
