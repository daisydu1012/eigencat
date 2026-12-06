"""Preview the cat-face dataset and evaluate PCA and JPEG compression."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


CENTER_HOLE = slice(24, 40)


def save_sample_grid(paths: list[Path]) -> None:
    sample = Random(42).sample(paths, 16)
    tile_size = 128
    grid = Image.new("RGB", (4 * tile_size, 4 * tile_size))

    for index, path in enumerate(sample):
        with Image.open(path) as image:
            tile = image.convert("RGB").resize((tile_size, tile_size))
        row, column = divmod(index, 4)
        grid.paste(tile, (column * tile_size, row * tile_size))

    output = Path("figures/sample-cats.png")
    output.parent.mkdir(exist_ok=True)
    grid.save(output)
    print(f"Saved {output} using 16 of {len(paths):,} images.")


def load_pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != (64, 64):
            raise ValueError(f"Expected a 64 × 64 image at {path}, got {image.size}.")
        return np.asarray(image.convert("RGB"), dtype=np.float32).ravel() / 255


def mean_psnr(errors: np.ndarray) -> float:
    with np.errstate(divide="ignore"):
        return float(np.mean(-10 * np.log10(errors)))


def evaluate_pca(train: list[Path], originals: np.ndarray) -> None:
    budgets = (32, 64, 128, 256)
    training_pixels = np.empty((len(train), 64 * 64 * 3), dtype=np.float32)
    for index, path in enumerate(train):
        training_pixels[index] = load_pixels(path)

    pca = PCA(n_components=max(budgets), svd_solver="randomized", random_state=42)
    training_scores = pca.fit_transform(training_pixels)
    del training_pixels
    low = training_scores.min(axis=0)
    step = (training_scores.max(axis=0) - low) / 255
    step[step == 0] = 1
    scores = pca.transform(originals)
    encoded = np.clip(np.rint((scores - low) / step), 0, 255).astype(np.uint8)

    comparison = Image.new("RGB", (64 * (len(budgets) + 1), 64))
    original_rgb = np.rint(originals[0].reshape(64, 64, 3) * 255).astype(np.uint8)
    comparison.paste(Image.fromarray(original_rgb), (0, 0))
    print(f"PCA trained on {len(train):,} images and evaluated on {len(originals):,} validation images.")
    for column, budget in enumerate(budgets, start=1):
        payloads = np.ascontiguousarray(encoded[:, :budget])
        decoded = payloads * step[:budget] + low[:budget]
        reconstructed = (decoded @ pca.components_[:budget] + pca.mean_).clip(0, 1)
        errors = np.mean((originals - reconstructed) ** 2, axis=1)
        print(f"{payloads[0].nbytes:3} bytes per image | Mean validation PSNR {mean_psnr(errors):.2f} dB")
        rgb = np.rint(reconstructed[0].reshape(64, 64, 3) * 255).astype(np.uint8)
        comparison.paste(Image.fromarray(rgb), (column * 64, 0))

    output = Path("figures/pca-validation-reconstructions.png")
    comparison.resize((comparison.width * 2, 128), Image.Resampling.NEAREST).save(output)
    print(f"Saved {output} (original, then 32, 64, 128, and 256 bytes).")
    evaluate_center_repair(originals, pca, low, step)


def evaluate_center_repair(
    originals: np.ndarray, pca: PCA, low: np.ndarray, step: np.ndarray
) -> None:
    hole = np.zeros((64, 64, 3), dtype=bool)
    hole[CENTER_HOLE, CENTER_HOLE] = True
    hole = hole.ravel()
    visible = ~hole
    components = pca.components_[:128]
    observed_basis = components[:, visible]

    # Fit the PCA coefficients from observed pixels with fixed ridge regularization.
    ridge = observed_basis @ observed_basis.T
    ridge.flat[:: ridge.shape[0] + 1] += 0.01
    residuals = originals[:, visible] - pca.mean_[visible]
    coefficients = np.linalg.solve(ridge, (residuals @ observed_basis.T).T).T
    payloads = np.clip(
        np.rint((coefficients - low[:128]) / step[:128]), 0, 255
    ).astype(np.uint8)
    decoded = payloads * step[:128] + low[:128]

    target = originals[:, hole]
    mean_fill = np.broadcast_to(pca.mean_[hole], target.shape)
    pca_fill = (decoded @ components[:, hole] + pca.mean_[hole]).clip(0, 1)
    print(f"Center-square repair on {len(originals):,} validation images (16 × 16 hole).")
    for name, filled in (("Mean cat", mean_fill), ("PCA", pca_fill)):
        errors = np.mean((target - filled) ** 2, axis=1)
        print(f"{name} | Mean masked-region PSNR {mean_psnr(errors):.2f} dB")

    grid = Image.new("RGB", (256, 256))
    for row, original in enumerate(originals[:4]):
        repairs = []
        for filled in (0, mean_fill[row], pca_fill[row]):
            repaired = original.copy()
            repaired[hole] = filled
            repairs.append(repaired)
        for column, pixels in enumerate((original, *repairs)):
            rgb = np.rint(pixels.reshape(64, 64, 3) * 255).astype(np.uint8)
            grid.paste(Image.fromarray(rgb), (column * 64, row * 64))

    output = Path("figures/center-square-repair.png")
    grid.resize((512, 512), Image.Resampling.NEAREST).save(output)
    print(f"Saved {output} (original, damaged, mean cat, and PCA).")


def evaluate_jpeg(originals: np.ndarray) -> None:
    print(f"JPEG evaluated on the same {len(originals):,} validation images.")
    for quality in (1, 10, 25, 50, 75, 95):
        sizes = np.empty(len(originals), dtype=np.int64)
        errors = np.empty(len(originals), dtype=np.float32)
        for index, original in enumerate(originals):
            rgb = np.rint(original.reshape(64, 64, 3) * 255).astype(np.uint8)
            with BytesIO() as jpeg_file:
                Image.fromarray(rgb).save(jpeg_file, format="JPEG", quality=quality, optimize=True)
                sizes[index] = jpeg_file.tell()
                jpeg_file.seek(0)
                with Image.open(jpeg_file) as image:
                    reconstructed = np.asarray(image.convert("RGB"), dtype=np.float32).ravel() / 255
            errors[index] = np.mean((original - reconstructed) ** 2)

        print(
            f"JPEG quality {quality:2} | Mean size {np.mean(sizes):7.1f} bytes per image "
            f"| Mean validation PSNR {mean_psnr(errors):.2f} dB"
        )


def main() -> None:
    parser = ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--autoencoder-pilot", action="store_true")
    mode.add_argument("--train-autoencoder", action="store_true")
    mode.add_argument("--train-center-repair", action="store_true")
    args = parser.parse_args()
    paths = sorted(Path("data/cats").glob("*.jpg"))
    if len(paths) < 400:
        raise SystemExit("Expected the cat-face dataset in data/cats/. See data/README.md.")

    development, _ = train_test_split(paths, test_size=0.2, random_state=42)
    train, validation = train_test_split(development, test_size=0.1, random_state=42)
    originals = np.stack([load_pixels(path) for path in validation])
    if args.autoencoder_pilot or args.train_autoencoder or args.train_center_repair:
        from src.autoencoder import train_autoencoder

        training_paths = train[:1024] if args.autoencoder_pilot else train
        training = np.empty((len(training_paths), originals.shape[1]), dtype=np.float32)
        for index, path in enumerate(training_paths):
            training[index] = load_pixels(path)
        epochs = 5 if args.autoencoder_pilot else 10
        filename = "autoencoder-128-byte-pilot.png" if args.autoencoder_pilot else "autoencoder-128-byte-validation.png"
        if args.train_center_repair:
            filename = "autoencoder-center-repair.png"
        train_autoencoder(
            training, originals, epochs=epochs, output=Path("figures") / filename,
            hole=CENTER_HOLE if args.train_center_repair else None,
        )
        return

    save_sample_grid(paths)
    evaluate_pca(train, originals)
    evaluate_jpeg(originals)
