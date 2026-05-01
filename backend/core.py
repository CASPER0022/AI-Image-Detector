import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.stats import skew, kurtosis
from skimage.feature import local_binary_pattern

def compute_luminance(image_path):
    """
    Reads an image and converts it to luminance using the specific formula:
    L(x,y) = 0.2126R + 0.7152G + 0.0722B
    """
    # Read image in BGR format (OpenCV default)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Convert to RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # Extract channels
    R = img_rgb[:, :, 0]
    G = img_rgb[:, :, 1]
    B = img_rgb[:, :, 2]
    
    # Compute luminance
    # Using float32 to prevent overflow/underflow during gradient calculation
    luminance = 0.2126 * R + 0.7152 * G + 0.0722 * B
    return luminance.astype(np.float32)

def compute_gradients(luminance):
    """
    Computes the spatial gradients Gx and Gy of the luminance image using Sobel operators.
    """
    # Compute Gx (∂L/∂x) using Sobel filter
    # cv2.CV_32F ensures we keep negative gradient values
    Gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=3)
    
    # Compute Gy (∂L/∂y) using Sobel filter
    Gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=3)
    
    return Gx, Gy

def visualize_gradients(luminance, Gx, Gy, output_path=None):
    """
    Plots the luminance, Gx, and Gy for visual inspection.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot Luminance
    ax1 = axes[0]
    im1 = ax1.imshow(luminance, cmap='gray')
    ax1.set_title("Luminance L(x,y)")
    ax1.axis('off')
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    
    # Plot Gx
    ax2 = axes[1]
    # coolwarm is good for showing positive vs negative gradients (edges)
    im2 = ax2.imshow(Gx, cmap='coolwarm')
    ax2.set_title("Gradient Gx (Horizontal)")
    ax2.axis('off')
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    
    # Plot Gy
    ax3 = axes[2]
    im3 = ax3.imshow(Gy, cmap='coolwarm')
    ax3.set_title("Gradient Gy (Vertical)")
    ax3.axis('off')
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        print(f"Visualization saved to {output_path}")
    else:
        plt.show()

def extract_features(Gx, Gy):
    """
    Extracts statistical features from the gradient fields using PCA.
    This helps to differentiate between the natural gradient distribution of 
    real images vs the synthetic noise patterns of AI images.
    """
    # 1. Flatten the 2D gradient arrays into 1D vectors
    gx_flat = Gx.flatten()
    gy_flat = Gy.flatten()
    
    # 2. Stack them into a matrix M (Shape: N x 2)
    # Each row represents a pixel's [Gx, Gy] gradient vector
    M = np.column_stack((gx_flat, gy_flat))
    
    # 3. Apply Principal Component Analysis (PCA)
    pca = PCA(n_components=2)
    pca.fit(M)
    
    # The eigenvalues (explained variance) tell us how spread out the gradients are
    # in the principal directions.
    eigenvalues = pca.explained_variance_
    eigenvectors = pca.components_
    
    # Compute the raw covariance matrix for educational purposes
    # np.cov expects variables as rows, so we transpose M
    covariance_matrix = np.cov(M.T)
    
    return eigenvalues, eigenvectors, covariance_matrix

def classify_image(eigenvalues):
    """
    Classifies an image as Real or AI based on the PCA eigenvalues.
    This is a foundational mathematical threshold.
    """
    # Calculate a feature score: ratio of primary to secondary variance
    # Add a small epsilon to prevent division by zero
    epsilon = 1e-7
    variance_ratio = eigenvalues[0] / (eigenvalues[1] + epsilon)
    
    # ---------------------------------------------------------
    # NEW DATA-DRIVEN CALIBRATION (from calibrate.py)
    # Real Images Avg: 1.368
    # AI Images Avg:   1.447
    # Since AI is HIGHER than Real, our logic changes!
    # ---------------------------------------------------------
    THRESHOLD = 1.407
    
    # If the ratio is higher than the threshold, we flag it as AI.
    is_ai = bool(variance_ratio > THRESHOLD) 
    
    # Calculate a confidence score.
    # The further the variance_ratio is from the threshold, the more confident we are.
    distance = abs(variance_ratio - THRESHOLD)
    # A simple math function to map distance to a 50%-100% confidence
    confidence = min(99.9, 50.0 + (distance * 25.0))
    
    return {
        "is_ai": is_ai,
        "variance_ratio": float(variance_ratio),
        "confidence": float(confidence),
        "threshold": THRESHOLD
    }

def extract_advanced_features(image_path):
    """
    Extracts a high-dimensional feature vector for Machine Learning.
    Returns a flat list of ~10 numerical features.
    """
    # 1. Normalize properly (Center Crop to 256x256 instead of Resize!)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Could not read image at {image_path}")
        
    # We crop the center to preserve the EXACT pixel noise/texture.
    h, w = img_bgr.shape[:2]
    crop_size = 256
    
    if h < crop_size or w < crop_size:
        # Fallback if the image is incredibly tiny
        img_cropped = cv2.resize(img_bgr, (crop_size, crop_size))
    else:
        start_y = h // 2 - crop_size // 2
        start_x = w // 2 - crop_size // 2
        img_cropped = img_bgr[start_y:start_y+crop_size, start_x:start_x+crop_size]
    
    # Convert to grayscale directly for simplicity
    gray = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    # 2. Advanced Spatial Gradient Features
    Gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    Gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    
    abs_Gx = np.abs(Gx)
    abs_Gy = np.abs(Gy)
    
    f_mean_gx = np.mean(abs_Gx)
    f_mean_gy = np.mean(abs_Gy)
    f_std_gx = np.std(abs_Gx)
    f_std_gy = np.std(abs_Gy)
    
    # Flatten for skew/kurtosis
    flat_gx = abs_Gx.flatten()
    f_skew_gx = float(skew(flat_gx))
    f_kurt_gx = float(kurtosis(flat_gx))
    
    # Edge Density (Canny)
    # Convert back to uint8 for Canny
    gray_uint8 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    edges = cv2.Canny(gray_uint8, 100, 200)
    f_edge_density = np.sum(edges > 0) / (256 * 256)
    
    # 3. Frequency-Domain Features (FFT)
    f_transform = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.abs(f_shift)
    
    total_energy = np.sum(magnitude_spectrum ** 2)
    
    # Mask to find high-frequency energy
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    r = 30 # Radius for low frequencies
    y, x = np.ogrid[-crow:rows-crow, -ccol:cols-ccol]
    mask = x*x + y*y <= r*r
    
    low_freq_energy = np.sum(magnitude_spectrum[mask] ** 2)
    high_freq_energy = total_energy - low_freq_energy
    f_hf_ratio = high_freq_energy / (total_energy + 1e-7)
    
    # 4. Texture Features (LBP - Local Binary Patterns)
    # LBP is incredibly powerful for AI detection because diffusion models 
    # struggle to create natural micro-textures (like pores or fabric threads).
    radius = 1
    n_points = 8 * radius
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    
    # Get histogram of LBP
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp, density=True, bins=n_bins, range=(0, n_bins))
    f_lbp_std = np.std(hist)
    f_lbp_max = np.max(hist)
    
    # 5. Color Chrominance (YCbCr)
    # AI models often have statistical anomalies in the Color (CbCr) channels.
    img_ycbcr = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2YCrCb)
    Cr = img_ycbcr[:,:,1]
    Cb = img_ycbcr[:,:,2]
    
    f_cr_std = np.std(Cr)
    f_cb_std = np.std(Cb)
    
    # Return as an expanded 13-dimensional feature vector
    return [
        f_mean_gx, f_mean_gy, f_std_gx, f_std_gy, 
        f_skew_gx, f_kurt_gx, f_edge_density, f_hf_ratio,
        f_lbp_std, f_lbp_max, f_cr_std, f_cb_std
    ]

if __name__ == "__main__":
    print("Core image processing functions loaded.")
