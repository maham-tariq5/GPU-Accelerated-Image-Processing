import sys
import numpy as np
from PIL import Image
import warp as wp

# Initialize NVIDIA Warp
wp.init()
def make_gaussian_kernel(kern_size: int, sigma: float) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("Sigma must be positive.")

    # Create symmetric coordinate grid centered at 0
    half = kern_size // 2
    ax = np.arange(-half, half + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)

    # Evaluate 2D Gaussian function and normalize so weights sum to 1.0
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


@wp.func ## used for handling the borders
def reflect_index(idx: int, limit: int) -> int:
    if idx < 0:
        idx = -idx
    elif idx >= limit:
        idx = 2 * limit - 2 - idx
    # Final clamp safeguards against kernels larger than the image dimensions
    return wp.clamp(idx, 0, limit - 1)


@wp.kernel
def gaussian_blur_kernel(
    src: wp.array3d(dtype=float),
    dst: wp.array3d(dtype=float),
    weights: wp.array2d(dtype=float),
    height: int,
    width: int,
    proc_channels: int,
    total_channels: int,
    half_k: int,
):
    ##Apply a 2D Gaussian convolution to each pixel in parallel
    y, x = wp.tid()

    # Convolve only the colour/intensity channels
    for c in range(proc_channels):
        acc = float(0.0)
        for dy in range(-half_k, half_k + 1):
            ny = reflect_index(y + dy, height)
            for dx in range(-half_k, half_k + 1):
                nx = reflect_index(x + dx, width)
                w = weights[dy + half_k, dx + half_k]
                acc += src[ny, nx, c] * w
        dst[y, x, c] = wp.clamp(acc, 0.0, 255.0)

    # Copy alpha channel directly without filtering for RGBA images
    if total_channels == 4:
        dst[y, x, 3] = src[y, x, 3]


@wp.kernel
def unsharp_mask_kernel(
    orig: wp.array3d(dtype=float),
    blurred: wp.array3d(dtype=float),
    dst: wp.array3d(dtype=float),
    k: float,
    proc_channels: int,
    total_channels: int,
):
    # Combining original and blurred images using unsharp masking
    y, x = wp.tid()

    # Amplify high-frequency edge detail
    for c in range(proc_channels):
        val = orig[y, x, c] + k * (orig[y, x, c] - blurred[y, x, c])
        dst[y, x, c] = wp.clamp(val, 0.0, 255.0)

    # Copy alpha channel directly without modification for RGBA images
    if total_channels == 4:
        dst[y, x, 3] = orig[y, x, 3]


def parse_args():
    ##Parse and validate command-line arguments 
    if len(sys.argv) != 6:
        print(
            "Usage: python3 a3.py <-s|-n> <kernSize> <param> <inFileName> <outFileName>"
        )
        sys.exit(1)

    alg_type = sys.argv[1]
    if alg_type not in ("-s", "-n"):
        print("Error: algType must be -s (sharpen) or -n (noise removal).")
        sys.exit(1)

    try:
        kern_size = int(sys.argv[2])
        param = float(sys.argv[3])
    except ValueError:
        print("Error: kernSize must be an integer and param must be a number.")
        sys.exit(1)

    # Kernel must be positive and odd so it has a well-defined center pixel
    if kern_size <= 0 or kern_size % 2 == 0:
        print("Error: kernSize must be positive and odd.")
        sys.exit(1)

    in_file = sys.argv[4]
    out_file = sys.argv[5]
    return alg_type, kern_size, param, in_file, out_file


def main():
    alg_type, kern_size, param, in_file, out_file = parse_args()

    # Load input image and ensure its PIL mode is supported
    img = Image.open(in_file)
    mode = img.mode
    if mode not in ("L", "RGB", "RGBA"):
        print(f"Error: Unsupported image mode '{mode}'. Expected L, RGB, or RGBA.")
        sys.exit(1)

    # Convert to a unified 3D float32 array of shape (H, W, C)
    # Greyscale ('L') images are 2D, so add a trailing channel dimension
    img_np = np.array(img, dtype=np.float32)
    if mode == "L":
        img_np = img_np[:, :, np.newaxis]

    height, width, total_channels = img_np.shape
    proc_channels = 1 if mode == "L" else 3  # Exclude alpha channel from filtering
    half_k = kern_size // 2

    # Allocate Warp buffers on the active device
    src_wp = wp.array(img_np, dtype=float)
    tmp_wp = wp.zeros_like(src_wp)  
    dst_wp = wp.zeros_like(src_wp)

    if alg_type == "-n":
        # Noise removal: single-pass 2D Gaussian blur 
        sigma = param if param > 0 else max(1.0, kern_size / 6.0)
        weights_np = make_gaussian_kernel(kern_size, sigma)
        weights_wp = wp.array(weights_np, dtype=float)

        wp.launch(
            kernel=gaussian_blur_kernel,
            dim=(height, width),
            inputs=[
                src_wp,
                dst_wp,
                weights_wp,
                height,
                width,
                proc_channels,
                total_channels,
                half_k,
            ],
        )

    elif alg_type == "-s":
        # Sharpening: two-pass unsharp masking (param = scaling factor k)
        # Derive a standard sigma from kernel size for the blur pass
        sigma = max(1.0, kern_size / 6.0)
        weights_np = make_gaussian_kernel(kern_size, sigma)
        weights_wp = wp.array(weights_np, dtype=float)

        # Pass 1: Compute blurred image into tmp_wp
        wp.launch(
            kernel=gaussian_blur_kernel,
            dim=(height, width),
            inputs=[
                src_wp,
                tmp_wp,
                weights_wp,
                height,
                width,
                proc_channels,
                total_channels,
                half_k,
            ],
        )

        # Pass 2: Combine original and blurred images into dst_wp
        wp.launch(
            kernel=unsharp_mask_kernel,
            dim=(height, width),
            inputs=[
                src_wp,
                tmp_wp,
                dst_wp,
                param,
                proc_channels,
                total_channels,
            ],
        )

    # Copy result back to host
    out_np = np.clip(dst_wp.numpy(), 0, 255).astype(np.uint8)
    if mode == "L":
        out_np = out_np[:, :, 0] 

    out_img = Image.fromarray(out_np, mode=mode)
    out_img.save(out_file)


if __name__ == "__main__":
    main()