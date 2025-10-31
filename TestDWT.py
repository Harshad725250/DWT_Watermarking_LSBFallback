import numpy as np
import pywt
import os
from PIL import Image
from scipy.fftpack import dct, idct

# ========== PATHS ==========
current_path = os.path.dirname(__file__)
image = 'imagetest1.png'
watermark = 'qrcodetest1.png'

# ========== METRIC FUNCTIONS ==========
def mse(original, compared):
    return np.mean((original.astype(float) - compared.astype(float)) ** 2)

def psnr(original, compared):
    mse_value = mse(original, compared)
    if mse_value == 0:
        return float('inf')
    PIXEL_MAX = 255.0
    return 20 * np.log10(PIXEL_MAX / np.sqrt(mse_value))

# ========== ARNOLD TRANSFORM ==========
def arnold_transform(img, iterations=5):
    """Scrambles the watermark using Arnold Transform."""
    N = img.shape[0]
    transformed = np.copy(img)
    for _ in range(iterations):
        temp = np.zeros_like(transformed)
        for x in range(N):
            for y in range(N):
                new_x = (x + y) % N
                new_y = (x + 2 * y) % N
                temp[new_x, new_y] = transformed[x, y]
        transformed = temp
    return transformed

def inverse_arnold_transform(img, iterations=5):
    """Descrambles the watermark using Inverse Arnold Transform."""
    N = img.shape[0]
    transformed = np.copy(img)
    for _ in range(iterations):
        temp = np.zeros_like(transformed)
        for x in range(N):
            for y in range(N):
                new_x = (2 * x - y) % N
                new_y = (-x + y) % N
                temp[new_x, new_y] = transformed[x, y]
        transformed = temp
    return transformed

# ========== BASIC UTILITIES ==========
def print_image_from_array(image_array, name):
    image_array_copy = np.clip(image_array, 0, 255).astype("uint8")
    img = Image.fromarray(image_array_copy)
    path = os.path.join('result', name)
    img.save(path)
    print(f"[SUCCESS] Saved image: {path}")

# ========== IMAGE PROCESSING ==========
def convert_image(image_name, size):
    print(f"\n[INFO] Loading and resizing '{image_name}' to {size}x{size} pixels...")
    img = Image.open(os.path.join('pictures', image_name)).resize((size, size), Image.LANCZOS)
    img = img.convert('L')
    img.save(os.path.join('dataset', image_name))
    image_array = np.array(img.getdata(), dtype=float).reshape((size, size))
    print(f"[DEBUG] '{image_name}' converted to numpy array with shape: {image_array.shape}")
    return image_array

def process_coefficients(imArray, model, level):
    print(f"\n[INFO] Performing {model.upper()} wavelet decomposition at level {level}...")
    coeffs = pywt.wavedec2(data=imArray, wavelet=model, level=level)
    coeffs_H = list(coeffs)
    print(f"[DEBUG] Approximation coeffs (LL) shape: {coeffs_H[0].shape}")
    return coeffs_H

# ========== DCT EMBEDDING ==========
def apply_dct(image_array):
    size = image_array.shape[0]
    all_subdct = np.empty((size, size))
    for i in range(0, size, 8):
        for j in range(0, size, 8):
            subpixels = image_array[i:i+8, j:j+8]
            subdct = dct(dct(subpixels.T, norm="ortho").T, norm="ortho")
            all_subdct[i:i+8, j:j+8] = subdct
    return all_subdct

def inverse_dct(all_subdct):
    size = all_subdct.shape[0]
    all_subidct = np.empty((size, size))
    for i in range(0, size, 8):
        for j in range(0, size, 8):
            subidct = idct(idct(all_subdct[i:i+8, j:j+8].T, norm="ortho").T, norm="ortho")
            all_subidct[i:i+8, j:j+8] = subidct
    return all_subidct

def embed_watermark(watermark_array, orig_image):
    watermark_flat = watermark_array.ravel()
    ind = 0
    for x in range(0, orig_image.shape[0], 8):
        for y in range(0, orig_image.shape[1], 8):
            if ind < len(watermark_flat):
                subdct = orig_image[x:x+8, y:y+8]
                subdct[5][5] = watermark_flat[ind]
                orig_image[x:x+8, y:y+8] = subdct
                ind += 1
    return orig_image

def get_watermark(dct_watermarked_coeff, watermark_size):
    subwatermarks = []
    for x in range(0, dct_watermarked_coeff.shape[0], 8):
        for y in range(0, dct_watermarked_coeff.shape[1], 8):
            coeff_slice = dct_watermarked_coeff[x:x+8, y:y+8]
            subwatermarks.append(coeff_slice[5][5])
    watermark = np.array(subwatermarks).reshape(watermark_size, watermark_size)
    return watermark

# ========== LSB EMBEDDING + EXTRACTION ==========
def lsb_embed(image_array, watermark_array, bit_plane=0, key="secret"):
    print("\n[FALLBACK] Using LSB embedding due to poor PSNR.")
    np.random.seed(sum(ord(c) for c in key))
    flat_image = image_array.flatten().astype(np.uint8)
    flat_watermark = (watermark_array.flatten() > 128).astype(np.uint8)
    idx = np.random.choice(len(flat_image), len(flat_watermark), replace=False)
    mask = ~(1 << bit_plane)
    flat_image[idx] = (flat_image[idx] & mask) | (flat_watermark << bit_plane)
    return flat_image.reshape(image_array.shape), idx

def lsb_extract(watermarked_image, watermark_size, idx, bit_plane=0):
    flat_image = watermarked_image.flatten().astype(np.uint8)
    bits = (flat_image[idx] >> bit_plane) & 1
    watermark = (bits.reshape(watermark_size, watermark_size) * 255).astype(np.uint8)
    print_image_from_array(watermark, 'recovered_watermark_LSB.jpg')
    print(f"[SUCCESS] Extracted LSB watermark shape: {watermark.shape}")
    return watermark

# ========== MAIN PIPELINE ==========
def w2d_with_lsb_fallback(lsb_bit_plane=0, lsb_key="secret-key-42", arnold_iterations=5):
    print("========== DWT-DCT Watermark Embedding (with LSB fallback & Arnold Scrambling) ==========")
    model, level = 'haar', 1

    image_array = convert_image(image, 2048)
    watermark_array = convert_image(watermark, 128)

    # Step 1: Scramble watermark using Arnold Transform
    scrambled_watermark = arnold_transform(watermark_array, iterations=arnold_iterations)
    print_image_from_array(scrambled_watermark, 'scrambled_watermark.jpg')
    print("[INFO] Watermark scrambled using Arnold Transform.")

    coeffs_image = process_coefficients(image_array, model, level)
    dct_array = apply_dct(coeffs_image[0])
    dct_array = embed_watermark(scrambled_watermark, dct_array)
    coeffs_image[0] = inverse_dct(dct_array)

    print("\n[INFO] Performing inverse wavelet reconstruction (IDWT)...")
    image_array_H = pywt.waverec2(coeffs_image, model)
    print("[INFO] Reconstruction complete.")
    print_image_from_array(image_array_H, 'image_with_watermark_intermediate.jpg')

    # Quality metrics
    cover_img = np.array(Image.open(os.path.join('dataset', image)).convert('L'))
    watermarked_img = np.array(Image.open(os.path.join('result', 'image_with_watermark_intermediate.jpg')).convert('L'))

    mse_cover = mse(cover_img, watermarked_img)
    psnr_cover = psnr(cover_img, watermarked_img)
    print(f"[METRIC] Cover vs. Watermarked → MSE: {mse_cover:.3f}, PSNR: {psnr_cover:.3f} dB")

    # Fallback condition
    if psnr_cover < 30:
        print(f"[WARN] PSNR = {psnr_cover:.2f} dB < 30 → Switching to LSB fallback.")
        lsb_watermarked, idx = lsb_embed(image_array, scrambled_watermark, bit_plane=lsb_bit_plane, key=lsb_key)
        print_image_from_array(lsb_watermarked, 'image_with_watermark_LSB.jpg')

        # Extraction (LSB)
        recovered_wm_scrambled = lsb_extract(lsb_watermarked, 128, idx, bit_plane=lsb_bit_plane)

        # Step 2: Descramble the recovered watermark
        recovered_wm = inverse_arnold_transform(recovered_wm_scrambled, iterations=arnold_iterations)
        print_image_from_array(recovered_wm, 'recovered_watermark_LSB_Arnold.jpg')
        print("[INFO] Arnold descrambling complete (LSB path).")

        watermark_img = np.array(Image.open(os.path.join('dataset', watermark)).convert('L'))
        mse_wm = mse(watermark_img, recovered_wm)
        psnr_wm = psnr(watermark_img, recovered_wm)
        print(f"[METRIC] LSB Watermark vs. Recovered (After Descrambling) → MSE: {mse_wm:.3f}, PSNR: {psnr_wm:.3f} dB")

    else:
        print("[INFO] PSNR acceptable → DWT-DCT embedding retained.")
        print_image_from_array(image_array_H, 'image_with_watermark_final.jpg')

        # Extraction (DWT-DCT)
        coeffs_wm = process_coefficients(image_array_H, model, level)
        dct_wm = apply_dct(coeffs_wm[0])
        recovered_wm_scrambled = get_watermark(dct_wm, 128)

        # Step 2: Descramble the watermark
        recovered_wm = inverse_arnold_transform(recovered_wm_scrambled, iterations=arnold_iterations)
        print_image_from_array(recovered_wm, 'recovered_watermark_DWT_DCT_Arnold.jpg')
        print("[INFO] Arnold descrambling complete (DWT-DCT path).")

        watermark_img = np.array(Image.open(os.path.join('dataset', watermark)).convert('L'))
        mse_wm = mse(watermark_img, recovered_wm)
        psnr_wm = psnr(watermark_img, recovered_wm)
        print(f"[METRIC] DWT-DCT Watermark vs. Recovered (After Descrambling) → MSE: {mse_wm:.3f}, PSNR: {psnr_wm:.3f} dB")


if __name__ == "__main__":
    w2d_with_lsb_fallback(lsb_bit_plane=0, lsb_key="secret-key-42", arnold_iterations=5)
