# dwt_dct_watermarking_optimized.py
import numpy as np
import pywt
from pathlib import Path
from PIL import Image
from scipy.fftpack import dct, idct

# -----------------------
# Utilities
# -----------------------
def open_gray_image(path: Path, size: int = None, keep_aspect=True) -> np.ndarray:
    """Open image, convert to grayscale. Optionally resize with aspect ratio preserved."""
    img = Image.open(path).convert("L")
    if size:
        if keep_aspect:
            img.thumbnail((size, size), Image.BICUBIC)
            new_img = Image.new("L", (size, size), 0)  # black padded background
            offset_x = (size - img.width) // 2
            offset_y = (size - img.height) // 2
            new_img.paste(img, (offset_x, offset_y))
            img = new_img
        else:
            img = img.resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32)

def save_gray_image(array: np.ndarray, out_path: Path):
    """Clip to 0–255 and save as grayscale image."""
    a = np.clip(array, 0, 255).astype(np.uint8)
    Image.fromarray(a).save(out_path)

def crop_to_multiple_of_8(arr: np.ndarray):
    """Crop array so both dimensions are divisible by 8."""
    h, w = arr.shape
    return arr[:h - h % 8, :w - w % 8]

# -----------------------
# Vectorized Block DCT/IDCT (faster)
# -----------------------
def dct2(block):
    return dct(dct(block.T, norm="ortho").T, norm="ortho")

def idct2(block):
    return idct(idct(block.T, norm="ortho").T, norm="ortho")

def apply_block_dct(img, block=8):
    h, w = img.shape
    reshaped = img.reshape(h//block, block, w//block, block)
    reshaped = reshaped.swapaxes(1,2)
    dct_blocks = np.array([[dct2(reshaped[i,j]) for j in range(reshaped.shape[1])]
                            for i in range(reshaped.shape[0])])
    return dct_blocks.swapaxes(1,2).reshape(h,w)

def apply_block_idct(dct_img, block=8):
    h, w = dct_img.shape
    reshaped = dct_img.reshape(h//block, block, w//block, block)
    reshaped = reshaped.swapaxes(1,2)
    idct_blocks = np.array([[idct2(reshaped[i,j]) for j in range(reshaped.shape[1])]
                             for i in range(reshaped.shape[0])])
    return idct_blocks.swapaxes(1,2).reshape(h,w)

# -----------------------
# Wavelet helpers
# -----------------------
def dwt2_image(image_array: np.ndarray, wavelet="haar", level=1):
    coeffs = pywt.wavedec2(image_array, wavelet=wavelet, level=level)
    arr, slices = pywt.coeffs_to_array(coeffs)
    return arr, slices

def idwt2_from_array(arr, slices, wavelet="haar"):
    coeffs = pywt.array_to_coeffs(arr, slices, output_format="wavedec2")
    return pywt.waverec2(coeffs, wavelet=wavelet)

# -----------------------
# Watermark embedding
# -----------------------
def embed_watermark_in_dct_approx(cover_image, watermark, wavelet="haar", level=1, amp=5.0):
    cover_image = crop_to_multiple_of_8(cover_image)

    arr, slices = dwt2_image(cover_image, wavelet=wavelet, level=level)
    arr_dct = apply_block_dct(arr)

    w_h, w_w = watermark.shape
    max_blocks = (arr.shape[0] // 8) * (arr.shape[1] // 8)
    if w_h * w_w > max_blocks:
        raise ValueError("Watermark too large for available blocks in coefficient array")

    wm_flat = (watermark.ravel() - 128.0) / 255.0
    ind = 0
    for bx in range(arr.shape[0] // 8):
        for by in range(arr.shape[1] // 8):
            if ind >= wm_flat.size:
                break
            i, j = bx * 8, by * 8
            arr_dct[i+4, j+4] += amp * wm_flat[ind]  # embed at mid-frequency
            ind += 1
        if ind >= wm_flat.size:
            break

    arr_idct = apply_block_idct(arr_dct)
    reconstructed = idwt2_from_array(arr_idct, slices, wavelet=wavelet)
    return reconstructed

def extract_watermark_from_dct_approx(stego_image, watermark_shape, wavelet="haar", level=1, amp=5.0):
    arr, slices = dwt2_image(stego_image, wavelet=wavelet, level=level)
    arr_dct = apply_block_dct(arr)

    w_h, w_w = watermark_shape
    wm_vals = []
    ind = 0
    for bx in range(arr.shape[0] // 8):
        for by in range(arr.shape[1] // 8):
            if ind >= w_h * w_w:
                break
            i, j = bx * 8, by * 8
            wm_vals.append(arr_dct[i+4, j+4])
            ind += 1
        if ind >= w_h * w_w:
            break

    wm_vals = np.array(wm_vals[:w_h*w_w], dtype=np.float32)
    recovered = (wm_vals / amp) * 255.0 + 128.0
    return np.clip(recovered, 0, 255).reshape((w_h, w_w)).astype(np.uint8)

# -----------------------
# Example workflow
# -----------------------
def example_workflow():
    base = Path.cwd()
    pictures = base / "pictures"
    results = base / "result"
    pictures.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)

    cover_path = pictures / "cover.png"
    wm_path = pictures / "watermark.png"

    cover = open_gray_image(cover_path, size=1024, keep_aspect=True)
    watermark = open_gray_image(wm_path, size=128, keep_aspect=True)

    stego = embed_watermark_in_dct_approx(cover, watermark, wavelet="haar", level=1, amp=5.0)
    save_gray_image(stego, results / "image_with_dwt_dct_watermark.jpg")

    recovered_wm = extract_watermark_from_dct_approx(stego, watermark.shape, wavelet="haar", level=1, amp=5.0)
    Image.fromarray(recovered_wm).save(results / "recovered_wm_from_dct.jpg")

if __name__ == "__main__":
    example_workflow()
