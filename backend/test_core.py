import os
import sys
from core import compute_luminance, compute_gradients, visualize_gradients, extract_features, classify_image

def test_pipeline():
    # Replace this with the path to the generated image
    image_path = r"C:\Users\ALBIN JOHN\.gemini\antigravity\brain\67e21151-f773-4db8-9dc7-36905f037632\test_jet_plane_1777630571161.png"
    output_path = r"e:\AI_Image_Detector\backend\gradient_visualization.png"
    
    if not os.path.exists(image_path):
        print(f"Error: Test image not found at {image_path}")
        return

    print("1. Computing Luminance...")
    luminance = compute_luminance(image_path)
    print(f"   Luminance shape: {luminance.shape}, dtype: {luminance.dtype}")

    print("2. Computing Gradients...")
    Gx, Gy = compute_gradients(luminance)
    print(f"   Gx shape: {Gx.shape}, dtype: {Gx.dtype}")
    print(f"   Gy shape: {Gy.shape}, dtype: {Gy.dtype}")

    print("3. Visualizing...")
    visualize_gradients(luminance, Gx, Gy, output_path=output_path)
    print(f"Visualization saved to {output_path}")

    print("\n4. Extracting Features (PCA)...")
    eigenvalues, eigenvectors, covariance_matrix = extract_features(Gx, Gy)
    print("   Covariance Matrix:")
    print(covariance_matrix)
    print("   PCA Eigenvalues (Variance):")
    print(eigenvalues)
    print("   PCA Eigenvectors (Principal Components):")
    print(eigenvectors)

    print("\n5. Classifying Image...")
    result = classify_image(eigenvalues)
    
    print("   --- CLASSIFICATION RESULT ---")
    print(f"   Prediction: {'AI GENERATED' if result['is_ai'] else 'REAL PHOTOGRAPH'}")
    print(f"   Confidence: {result['confidence']:.1f}%")
    print(f"   Variance Ratio Score: {result['variance_ratio']:.3f} (Threshold: {result['threshold']})")
    print("   -----------------------------")

    print("\nDone.")

if __name__ == "__main__":
    test_pipeline()
