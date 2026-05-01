# AI Image Authenticity Detector using Gradient Field Analysis

This document outlines the end-to-end plan for building your full-stack AI image detection project. The goal is to build an application that analyzes the gradient fields of uploaded images to distinguish between real photographs and AI-generated content using Principal Component Analysis (PCA), providing a highly interpretable and lightweight alternative to deep learning models.

## User Review Required

> [!IMPORTANT]
> Please review the architecture, tech stack, and the phased approach. I have structured this to be built incrementally so we can focus on learning the core concepts at each step.
> **I will not move to the next phase without your explicit approval.**

## Open Questions

1. **Database:** Do you have a preference between PostgreSQL and MongoDB? I recommend PostgreSQL as it is an industry standard and pairs excellently with Python/FastAPI, but MongoDB is also great if you want to learn NoSQL.
2. **Design Aesthetics:** I plan to use Vanilla CSS to build a highly premium, custom, and dynamic user interface with glassmorphism and smooth animations. Are you comfortable with this, or do you have a specific CSS framework in mind?
3. **Initial Classifier:** For the classification step (Phase 3), would you like to start by analyzing the raw PCA eigenvalues to find a manual mathematical threshold, or should we jump straight into training a simple Scikit-learn model (like Logistic Regression) on those features?

## Proposed Architecture & Data Flow

1. **User Upload**: The user uploads an image via the Next.js frontend (drag-and-drop).
2. **API Request**: The frontend sends the image to the FastAPI backend via a `POST /api/analyze` request.
3. **Processing Pipeline**:
   - The backend reads the image into memory.
   - Converts the image to luminance: `L(x,y) = 0.2126R + 0.7152G + 0.0722B`.
   - Computes gradients using Sobel filters to find `Gx` and `Gy`.
4. **Feature Extraction**:
   - The gradient vectors are flattened into a matrix `M`.
   - The covariance matrix `C` is computed.
   - PCA is applied to extract principal components.
5. **Classification**: The mathematical features from PCA are evaluated to determine the authenticity score.
6. **Response**: The backend returns the classification, confidence score, and generated visual maps (e.g., gradient heatmap).
7. **Database Logging**: The backend asynchronously logs the request and result to the database.
8. **UI Rendering**: The frontend displays the results with smooth animations and explainable metrics.

## Tech Stack

- **Frontend**: Next.js (React) for a robust, SEO-friendly web app.
- **Backend**: FastAPI (Python) - Exceptionally fast, auto-generates Swagger docs, and is native to the Python ML ecosystem.
- **Image Processing**: OpenCV (`cv2`) and NumPy.
- **Machine Learning**: Scikit-learn.
- **Database**: PostgreSQL (via SQLAlchemy for ORM).
- **Deployment**: Docker (Backend), Vercel (Frontend), Railway/Render (Backend Hosting).

## Implementation Phases

To ensure a strong learning focus, we will build this step-by-step:

### Phase 1: Image Processing Pipeline (Core Math)
- Set up a Python script in `e:\AI_Image_Detector\backend`.
- Implement image loading and the exact luminance conversion formula.
- Compute the spatial gradients (`Gx`, `Gy`).
- Visualize the gradient fields.

### Phase 2: Feature Extraction (The "AI" part)
- Flatten the 2D gradient arrays into mathematical vectors.
- Compute the Covariance Matrix.
- Apply PCA to extract the eigenvalues/eigenvectors.
- Analyze the statistical differences between a sample real and fake image.

### Phase 3: Classifier Logic
- Build a classification function based on the PCA variance ratios.
- Implement a confidence score metric.
- Generate explainability outputs (e.g., highlighting anomalous gradient regions).

### Phase 4: Backend API (FastAPI)
- Create a FastAPI application.
- Build the REST API endpoint for image upload and analysis.
- Connect the pipeline from Phases 1-3.
- Review the auto-generated Swagger documentation.

### Phase 5: Frontend UI (Next.js)
- Initialize the Next.js project in `e:\AI_Image_Detector\frontend`.
- Build a premium, dynamic user interface.
- Implement the drag-and-drop file upload component.
- Integrate with the backend API to display results, heatmaps, and stats.

### Phase 6: Database Integration
- Set up a local PostgreSQL database.
- Connect the FastAPI backend to the DB to store history.
- Create an endpoint/UI component to view past analyses.

### Phase 7: Deployment & Resume Prep
- Write a `Dockerfile` for the backend.
- Discuss hosting platforms (Vercel, Railway).
- Draft the resume bullet points highlighting the architecture and mathematical approach.

## Verification Plan

### Automated Tests
- We will write small Python tests to verify the matrix math (e.g., ensuring our luminance calculation exactly matches the formula).
- We will test the FastAPI endpoints using standard HTTP testing tools.

### Manual Verification
- We will manually test the pipeline on a small dataset of known Real and AI-generated images to observe the PCA clustering behavior.
- We will verify the frontend works seamlessly on different screen sizes.
