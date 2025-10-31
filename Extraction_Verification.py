import cv2 # type: ignore
import numpy as np
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr # type: ignore
import os

# Paths (relative to your folder)
original_watermark = os.path.join('pictures', 'qrcodetest1.png')
extracted_watermark = os.path.join('result', 'recovered_watermark_LSB_Arnold.jpg')

# Load images
orig = cv2.imread(original_watermark, cv2.IMREAD_GRAYSCALE)
extr = cv2.imread(extracted_watermark, cv2.IMREAD_GRAYSCALE)

# Ensure both are the same size
extr = cv2.resize(extr, (orig.shape[1], orig.shape[0]))

# Compute metrics
mse_val = np.mean((orig - extr) ** 2)
psnr_val = psnr(orig, extr, data_range=255)
ssim_val = ssim(orig, extr)
corr_val = np.corrcoef(orig.flatten(), extr.flatten())[0, 1]

# Print results
print(f"=== Extraction Verification ===")
print(f"MSE:  {mse_val:.4f}")
print(f"PSNR: {psnr_val:.2f} dB")
print(f"SSIM: {ssim_val:.4f}")
print(f"Correlation: {corr_val:.4f}")

# Optional detection threshold
if corr_val > 0.75:
    print("✅ Watermark detected successfully.")
else:
    print("❌ Watermark not detected clearly.")
