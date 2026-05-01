import os
from core import compute_luminance, compute_gradients, extract_features

def test_folder(folder_path):
    print(f"\n--- Testing images in {folder_path} ---")
    if not os.path.exists(folder_path) or not os.listdir(folder_path):
        print(f"No images found in {folder_path}. Please add some!")
        return []
        
    ratios = []
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
            
        file_path = os.path.join(folder_path, filename)
        try:
            luminance = compute_luminance(file_path)
            Gx, Gy = compute_gradients(luminance)
            eigenvalues, _, _ = extract_features(Gx, Gy)
            
            # Recalculate ratio exactly like core.py
            epsilon = 1e-7
            ratio = eigenvalues[0] / (eigenvalues[1] + epsilon)
            ratios.append(ratio)
            print(f"Image: {filename} -> Variance Ratio: {ratio:.3f}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            
    if ratios:
        avg = sum(ratios) / len(ratios)
        print(f">>> Average Ratio for {os.path.basename(folder_path).upper()}: {avg:.3f} <<<")
        return ratios
    return []

if __name__ == "__main__":
    print("=== MATH CALIBRATION TOOL ===")
    real_ratios = test_folder("calibration_images/real")
    ai_ratios = test_folder("calibration_images/ai")
    
    if real_ratios and ai_ratios:
        real_avg = sum(real_ratios) / len(real_ratios)
        ai_avg = sum(ai_ratios) / len(ai_ratios)
        
        # Calculate the perfect middle threshold
        perfect_threshold = (real_avg + ai_avg) / 2
        
        print("\n=== FINAL CALIBRATION RESULTS ===")
        print(f"Real Images Avg: {real_avg:.3f}")
        print(f"AI Images Avg:   {ai_avg:.3f}")
        print(f"-> RECOMMENDED THRESHOLD: {perfect_threshold:.3f}")
        print("\nTo fix your app, go to core.py and change THRESHOLD to this recommended value!")
