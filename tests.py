import os
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image

SCRIPT = "a3.py"
PROVIDED_IMAGES = ["b17_b.png", "b17_g.png", "b17.png", "blurry.jpeg", "citrus1.jpg"]

passed = 0
failed = 0

def run_a3(args):
    return subprocess.run(
        [sys.executable, SCRIPT] + [str(a) for a in args],
        capture_output=True,
        text=True,
    )

def report(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"[PASS] {name}")
    else:
        failed += 1
        print(f"[FAIL] {name}" + (f" -> {detail}" if detail else ""))

def main():
    if not os.path.exists(SCRIPT):
        print(f"Error: {SCRIPT} not found in current directory.")
        sys.exit(1)

    with tempfile.TemporaryDirectory() as tmp:
        # checking Mode, Size & Alpha Preservation on provided images
        for fname in PROVIDED_IMAGES:
            if not os.path.exists(fname):
                print(f"[SKIP] {fname} not found")
                continue

            ext = os.path.splitext(fname)[1]
            src_img = Image.open(fname)
            src_arr = np.array(src_img)

            for flag, param in [("-s", 1.5), ("-n", 1.5)]:
                out_path = os.path.join(tmp, f"out_{flag[1]}_{fname}")
                res = run_a3([flag, 5, param, fname, out_path])
                if res.returncode != 0 or not os.path.exists(out_path):
                    report(f"Mode/Alpha ({flag}) {fname}", False, res.stderr or res.stdout)
                    continue

                out_img = Image.open(out_path)
                out_arr = np.array(out_img)
                ok = (out_img.mode == src_img.mode) and (out_img.size == src_img.size)
                detail = f"mode {src_img.mode}->{out_img.mode}, size {src_img.size}->{out_img.size}"

                if src_img.mode == "RGBA":
                    alpha_same = np.array_equal(src_arr[:, :, 3], out_arr[:, :, 3])
                    ok = ok and alpha_same
                    if not alpha_same:
                        detail += ", alpha channel modified!"

                report(f"Mode/Size/Alpha ({flag}) {fname}", ok, detail)

        # Identity checks (k=0 for -s, kernSize=1 for -n and -s)
        grad = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        grad_path = os.path.join(tmp, "grad.png")
        Image.fromarray(grad, mode="L").save(grad_path)

        for label, args in [
            ("Identity -s k=0", ["-s", 5, 0.0]),
            ("Identity -n kernSize=1", ["-n", 1, 1.0]),
            ("Identity -s kernSize=1", ["-s", 1, 2.0]),
        ]:
            out_path = os.path.join(tmp, f"{label.replace(' ', '_')}.png")
            res = run_a3(args + [grad_path, out_path])
            if res.returncode == 0:
                out_arr = np.array(Image.open(out_path))
                max_diff = int(np.max(np.abs(grad.astype(int) - out_arr.astype(int))))
                report(label, max_diff == 0, f"max_diff={max_diff}")
            else:
                report(label, False, res.stderr or res.stdout)

        # checks normalized weights & no zero-padding dark border
        for val in [128, 255]:
            flat = np.full((32, 32, 3), val, dtype=np.uint8)
            flat_path = os.path.join(tmp, f"flat_{val}.png")
            Image.fromarray(flat, mode="RGB").save(flat_path)

            for flag, param in [("-n", 2.0), ("-s", 2.0)]:
                out_path = os.path.join(tmp, f"flat_{val}_{flag[1]}.png")
                res = run_a3([flag, 7, param, flat_path, out_path])
                if res.returncode == 0:
                    out_arr = np.array(Image.open(out_path))
                    max_diff = int(np.max(np.abs(flat.astype(int) - out_arr.astype(int))))
                    report(f"Uniform({val}) invariance ({flag})", max_diff == 0, f"max_diff={max_diff}")
                else:
                    report(f"Uniform({val}) invariance ({flag})", False, res.stderr or res.stdout)

        # Border pixels are actually processed (not left untouched)
        rng = np.random.default_rng(42)
        noisy_border = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        nb_path = os.path.join(tmp, "noisy_border.png")
        Image.fromarray(noisy_border, mode="RGB").save(nb_path)

        for flag, param in [("-n", 1.5), ("-s", 1.5)]:
            out_path = os.path.join(tmp, f"nb_{flag[1]}.png")
            res = run_a3([flag, 5, param, nb_path, out_path])
            if res.returncode == 0:
                out_arr = np.array(Image.open(out_path))
                diff = np.abs(noisy_border.astype(int) - out_arr.astype(int))
                edges_changed = all([
                    diff[0, :, :].max() > 0,
                    diff[-1, :, :].max() > 0,
                    diff[:, 0, :].max() > 0,
                    diff[:, -1, :].max() > 0,
                ])
                report(f"All 4 borders processed ({flag})", edges_changed)
            else:
                report(f"All 4 borders processed ({flag})", False, res.stderr or res.stdout)

        # Noise reduction actually reduces MSE against clean image
        clean = np.tile(np.linspace(40, 215, 64, dtype=np.float32), (64, 1))
        noisy = np.clip(clean + rng.normal(0, 25, clean.shape), 0, 255).astype(np.uint8)
        noisy_path = os.path.join(tmp, "noisy.png")
        denoised_path = os.path.join(tmp, "denoised.png")
        Image.fromarray(noisy, mode="L").save(noisy_path)

        res = run_a3(["-n", 5, 1.5, noisy_path, denoised_path])
        if res.returncode == 0:
            denoised = np.array(Image.open(denoised_path), dtype=np.float32)
            mse_before = float(np.mean((clean - noisy.astype(np.float32)) ** 2))
            mse_after = float(np.mean((clean - denoised) ** 2))
            report(
                "Noise reduction lowers MSE",
                mse_after < mse_before,
                f"MSE {mse_before:.1f} -> {mse_after:.1f}",
            )
        else:
            report("Noise reduction lowers MSE", False, res.stderr or res.stdout)

        # Kernel larger than image (5x5 image with 9x9 kernel)
        tiny = rng.integers(0, 256, size=(5, 5, 4), dtype=np.uint8)
        tiny_path = os.path.join(tmp, "tiny.png")
        tiny_out = os.path.join(tmp, "tiny_out.png")
        Image.fromarray(tiny, mode="RGBA").save(tiny_path)
        res = run_a3(["-n", 9, 2.0, tiny_path, tiny_out])
        report("Kernel larger than image (9x9 on 5x5 RGBA)", res.returncode == 0, res.stderr)

        # CLI error handling 
        bad_cases = [
            ("CLI: too few args", ["-s", 3, 1.0, grad_path]),
            ("CLI: invalid flag", ["-x", 3, 1.0, grad_path, os.path.join(tmp, "e.png")]),
            ("CLI: even kernSize", ["-s", 4, 1.0, grad_path, os.path.join(tmp, "e.png")]),
            ("CLI: negative kernSize", ["-n", -3, 1.0, grad_path, os.path.join(tmp, "e.png")]),
            ("CLI: zero kernSize", ["-n", 0, 1.0, grad_path, os.path.join(tmp, "e.png")]),
            ("CLI: non-numeric param", ["-s", 3, "abc", grad_path, os.path.join(tmp, "e.png")]),
        ]
        for label, args in bad_cases:
            res = run_a3(args)
            report(label, res.returncode != 0, f"expected non-zero exit, got {res.returncode}")

    print(f"\nResults: {passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()