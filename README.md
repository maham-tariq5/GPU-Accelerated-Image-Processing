# Parallel Image Processing with NVIDIA Warp

A parallel image filtering tool implemented in **Python** using **NVIDIA Warp**. It supports **2D Gaussian noise removal** (`-n`) and **two-pass unsharp mask sharpening** (`-s`) across grayscale (`L`), `RGB`, and `RGBA` images, preserving alpha channels and handling borders via reflected indexing.

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Prerequisites](#prerequisites)


## Overview
Image convolution and pixel-wise filtering are naturally data-parallel operations. By launching Warp kernels over a 2D grid matching the image dimensions `(height, width)`, each thread computes a single output pixel independently—eliminating race conditions while accelerating filtering across supported Warp devices.

## Features
- **Noise Removal (`-n`):** Applies a normalized 2D Gaussian low-pass filter to suppress high-frequency random noise while preserving overall image brightness.
- **Image Sharpening (`-s`):** Uses a two-pass unsharp masking pipeline (Gaussian blur + scaled high-frequency edge amplification).
- **Multi-Format Support:** Handles `L` (grayscale), `RGB`, and `RGBA` images with a single unified set of kernels; preserves exact dimensions, PIL mode, and unmodified alpha channels on `RGBA` images.
- **Boundary Safety:** Uses mirrored/reflected indexing (`reflect_index`) with a final clamp so border pixels are actively filtered without dark zero-padding frames or out-of-bounds reads—even if the kernel is larger than the image.
- **Input Validation:** Validates CLI argument count, mode flags, positive odd kernel sizes, numeric parameters, and supported PIL modes.

## How It Works
1. **Image Normalization:** `main()` loads the input image with Pillow and converts it into a 3D `float32` NumPy array of shape `(H, W, C)` (adding a trailing channel dimension for `L` images). `proc_channels` (`1` for `L`, `3` for `RGB`/`RGBA`) separates color/intensity channels from the alpha channel (`total_channels == 4`).
2. **Kernel Generation:** `make_gaussian_kernel(kern_size, sigma)` builds a symmetric 2D Gaussian weight matrix centered at `0` using:
   $$G(dx, dy) = \exp\left(-\frac{dx^2 + dy^2}{2\sigma^2}\right)$$
   and normalizes the weights so they sum to `1.0`.
3. **Warp Execution:**
   - **Noise Removal (`-n`):** Uses `param` as $\sigma$ (defaulting to $\max(1.0, \text{kernSize} / 6.0)$ if `param <= 0`) and launches `gaussian_blur_kernel` once from `src_wp` to `dst_wp`.
   - **Sharpening (`-s`):** Computes $\sigma = \max(1.0, \text{kernSize} / 6.0)$, runs `gaussian_blur_kernel` into an intermediate buffer `tmp_wp`, and then runs `unsharp_mask_kernel` using `param` as the scaling factor $k$:
     $$I_{\text{out}} = I_{\text{orig}} + k \cdot (I_{\text{orig}} - I_{\text{blur}})$$
4. **Border Handling (`@wp.func`):** `reflect_index(idx, limit)` mirrors negative indices (`-idx`) and indices past the far edge (`2 * limit - 2 - idx`), finishing with `wp.clamp(idx, 0, limit - 1)`.
5. **Output:** Results are clamped to `[0, 255]`, cast to `uint8`, reshaped back to 2D if grayscale, and saved in the original PIL mode.

## Prerequisites
- **Python 3**
- **NVIDIA Warp** (`warp-lang`)
- **NumPy**
- **Pillow** (`PIL`)

## Results

### Noise Reduction & Sharpening (`b17_g.png`)

| Original | Noise Reduction (`-n`) | Sharpened (`-s`) |
| :---: | :---: | :---: |
| <img src="b17_g.png" width="260" alt="Original b17_g image"> | <img src="b-17-noise.png" width="260" alt="b17_g with noise reduction"> | <img src="b17_g_shapren.png" width="260" alt="Sharpened b17_g image"> |

### Unsharp Mask Sharpening (`blurry.jpeg`)

| Original (Blurry) | After Sharpening (`-s`) |
| :---: | :---: |
| <img src="blurry.jpeg" width="380" alt="Original blurry image"> | <img src="blurry-sharpening.jpeg" width="380" alt="Sharpened blurry image"> |
