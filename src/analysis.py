"""Preview the cat-face dataset and evaluate PCA and JPEG compression."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


COMPRESSION_BUDGETS = (32, 64, 128, 256)

CENTER_HOLE = (slice(24, 40), slice(24, 40))
LEFT_HALF_HOLE = (slice(None), slice(0, 32))
REPAIR_REGIONS = {
    "center-square": CENTER_HOLE,
    "left-half": LEFT_HALF_HOLE,
    "right-half": (slice(None), slice(32, 64)),
}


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


def load_images(paths: list[Path]) -> np.ndarray:
    pixels = np.empty((len(paths), 64 * 64 * 3), dtype=np.float32)
    for index, path in enumerate(paths):
        pixels[index] = load_pixels(path)
    return pixels


def fit_pca(training_pixels: np.ndarray) -> tuple[PCA, np.ndarray, np.ndarray]:
    pca = PCA(n_components=256, svd_solver="randomized", random_state=42)
    training_scores = pca.fit_transform(training_pixels)
    low = training_scores.min(axis=0)
    step = (training_scores.max(axis=0) - low) / 255
    step[step == 0] = 1
    return pca, low, step


def evaluate_pca(train: list[Path], originals: np.ndarray) -> None:
    budgets = COMPRESSION_BUDGETS
    pca, low, step = fit_pca(load_images(train))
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
    evaluate_repair(originals, pca, low, step, CENTER_HOLE, "center-square")
    evaluate_repair(originals, pca, low, step, LEFT_HALF_HOLE, "left-half")


def evaluate_repair(
    originals: np.ndarray,
    pca: PCA,
    low: np.ndarray,
    step: np.ndarray,
    region: tuple[slice, slice],
    mask_name: str,
    *,
    split: str = "validation",
) -> None:
    hole = np.zeros((64, 64, 3), dtype=bool)
    hole[region] = True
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
    print(f"{mask_name.capitalize()} repair on {len(originals):,} {split} images.")
    for name, filled in (("Mean cat", mean_fill), ("PCA", pca_fill)):
        errors = np.mean((target - filled) ** 2, axis=1)
        print(f"{name} | Mean masked-region PSNR {mean_psnr(errors):.2f} dB")

    if split == "test":
        return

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

    output = Path("figures") / f"{mask_name}-repair.png"
    grid.resize((512, 512), Image.Resampling.NEAREST).save(output)
    print(f"Saved {output} (original, damaged, mean cat, and PCA).")


def pca_repair_values(
    originals: np.ndarray,
    pca: PCA,
    low: np.ndarray,
    step: np.ndarray,
    observed: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    components = pca.components_[:128]
    if observed is None:
        luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        basis = components.reshape(128, -1, 3) @ luma
        residuals = (originals - pca.mean_).reshape(len(originals), -1, 3) @ luma
        target, mean_fill, target_basis = originals, pca.mean_, components
    else:
        visible = np.repeat(observed.ravel(), 3)
        basis = components[:, visible]
        residuals = originals[:, visible] - pca.mean_[visible]
        target = originals[:, ~visible]
        mean_fill = pca.mean_[~visible]
        target_basis = components[:, ~visible]

    ridge = basis @ basis.T
    ridge.flat[:: ridge.shape[0] + 1] += 0.01
    coefficients = np.linalg.solve(ridge, (residuals @ basis.T).T).T
    payload = np.clip(np.rint((coefficients - low[:128]) / step[:128]), 0, 255).astype(np.uint8)
    decoded = payload * step[:128] + low[:128]
    repaired = (decoded @ target_basis + mean_fill).clip(0, 1)
    return target, mean_fill, repaired


def additional_pca_scores(
    originals: np.ndarray, pca: PCA, low: np.ndarray, step: np.ndarray, observed: np.ndarray | None
) -> tuple[float, float]:
    target, mean_fill, repaired = pca_repair_values(originals, pca, low, step, observed)
    return (
        mean_psnr(np.mean((target - mean_fill) ** 2, axis=1)),
        mean_psnr(np.mean((target - repaired) ** 2, axis=1)),
    )


def block_mask_groups(count: int):
    rng = np.random.default_rng(2026)
    groups = np.array_split(rng.permutation(count), 16)
    for group in groups:
        layout = np.ones((8, 8), dtype=bool)
        layout.flat[rng.choice(64, size=16, replace=False)] = False
        yield group, layout.repeat(8, axis=0).repeat(8, axis=1)


def evaluate_additional_damage(
    test_pixels: np.ndarray, pca: PCA, low: np.ndarray, step: np.ndarray, models: list
) -> None:
    from src.autoencoder import score_additional_damage

    block_scores = []
    group_sizes = []
    for group, visible in block_mask_groups(len(test_pixels)):
        pixels = test_pixels[group]
        baselines = additional_pca_scores(pixels, pca, low, step, visible)
        autoencoders = [score_additional_damage(model, pixels, visible) for model in models]
        block_scores.append((*baselines, *autoencoders))
        group_sizes.append(len(group))

    grayscale_baselines = additional_pca_scores(test_pixels, pca, low, step, None)
    grayscale_models = [score_additional_damage(model, test_pixels, None) for model in models]
    for name, scores in (
        ("Random blocks", np.average(block_scores, axis=0, weights=group_sizes)),
        ("Grayscale", (*grayscale_baselines, *grayscale_models)),
    ):
        mean_cat, pca_score, *values = scores
        print(f"{name} | Mean cat {mean_cat:.2f} dB | PCA {pca_score:.2f} dB | "
              f"Autoencoder {np.mean(values):.2f} ± {np.std(values, ddof=1):.2f} dB")


def nearest_neighbor_psnr(
    training: np.ndarray, test: np.ndarray, observed: np.ndarray | None
) -> float:
    if observed is None:
        luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        references = training.reshape(len(training), -1, 3) @ luma
        queries = test.reshape(len(test), -1, 3) @ luma
        target = slice(None)
    else:
        visible = np.repeat(observed.ravel(), 3)
        references = np.ascontiguousarray(training[:, visible])
        queries = np.ascontiguousarray(test[:, visible])
        target = ~visible

    reference_norms = np.einsum("ij,ij->i", references, references)
    errors = np.empty(len(test), dtype=np.float32)
    for start in range(0, len(test), 128):
        rows = slice(start, start + 128)
        distances = queries[rows] @ references.T
        distances *= -2
        distances += reference_norms
        nearest = distances.argmin(axis=1)
        errors[rows] = np.mean((test[rows, target] - training[nearest][:, target]) ** 2, axis=1)
    return mean_psnr(errors)


def evaluate_repair_baselines(
    training: np.ndarray, validation: np.ndarray, test_paths: list[Path]
) -> None:
    from src.autoencoder import score_additional_damage, train_autoencoder

    models = [
        train_autoencoder(training, validation, epochs=10, output=None, seed=seed)
        for seed in (42, 43, 44)
    ]
    pca, low, step = fit_pca(training)
    test = load_images(test_paths)
    mean_face = pca.mean_

    def scores(pixels: np.ndarray, observed: np.ndarray | None) -> list[float]:
        mean_score, pca_score = additional_pca_scores(pixels, pca, low, step, observed)
        return [
            mean_score,
            pca_score,
            nearest_neighbor_psnr(training, pixels, observed),
            *(score_additional_damage(model, pixels, observed, mean_face=mean_face) for model in models),
        ]

    def report(name: str, results: list[float] | np.ndarray) -> None:
        mean_score, pca_score, nearest, *plain = results
        print(f"{name} | Mean cat {mean_score:.2f} dB | PCA {pca_score:.2f} dB | "
              f"Nearest neighbor {nearest:.2f} dB | "
              f"Compression autoencoder {np.mean(plain):.2f} ± {np.std(plain, ddof=1):.2f} dB", flush=True)

    for name, region in REPAIR_REGIONS.items():
        observed = np.ones((64, 64), dtype=bool)
        observed[region] = False
        report(name, scores(test, observed))

    block_scores, group_sizes = [], []
    for group, observed in block_mask_groups(len(test)):
        block_scores.append(scores(test[group], observed))
        group_sizes.append(len(group))
    report("Random blocks", np.average(block_scores, axis=0, weights=group_sizes))
    report("Grayscale", scores(test, None))


def unique_images(paths: list[Path]) -> list[Path]:
    seen = set()
    unique = []
    for path in paths:
        key = sha256(load_pixels(path)).digest()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def evaluate_jpeg(
    originals: np.ndarray, *, split: str = "validation"
) -> list[tuple[float, float]]:
    print(f"JPEG evaluated on the same {len(originals):,} {split} images.")
    results = []
    for quality in (1, 10, 25, 50, 75, 95):
        sizes = np.empty(len(originals), dtype=np.int64)
        errors = np.empty(len(originals), dtype=np.float32)
        for index, original in enumerate(originals):
            sizes[index], reconstructed = jpeg_round_trip(original, quality)
            errors[index] = np.mean((original - reconstructed) ** 2)

        size, psnr = float(np.mean(sizes)), mean_psnr(errors)
        results.append((size, psnr))
        print(
            f"JPEG quality {quality:2} | Mean size {size:7.1f} bytes per image "
            f"| Mean {split} PSNR {psnr:.2f} dB"
        )

    return results


def save_reconstructions(training: np.ndarray, validation: np.ndarray, test: list[Path]) -> None:
    import matplotlib.pyplot as plt
    from src.detection import detection_model, detection_model_directory
    from src.recognition import reconstruct_with_autoencoder

    originals = load_images(test[:4])
    pca, low, step = fit_pca(training)
    encoded = np.clip(np.rint((pca.transform(originals) - low) / step), 0, 255).astype(np.uint8)
    cache = detection_model_directory(training, validation)
    columns = [("Original", originals)]
    for budget in (32, 128, 256):
        decoded = encoded[:, :budget] * step[:budget] + low[:budget]
        restored = (decoded @ pca.components_[:budget] + pca.mean_).clip(0, 1)
        model = detection_model(training, validation, cache, budget, seed=42)
        columns.append((f"PCA\n{budget} bytes", restored))
        columns.append((f"Autoencoder\n{budget} bytes", reconstruct_with_autoencoder(model, originals, budget=budget)))

    fig, axes = plt.subplots(len(originals), len(columns), figsize=(12, 7.4))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.91, wspace=.04, hspace=.04)
    for col, (title, images) in enumerate(columns):
        axes[0, col].set_title(title, fontsize=12)
        for ax, pixels in zip(axes[:, col], images):
            ax.imshow(pixels.reshape(64, 64, 3), interpolation="nearest")
            ax.set_axis_off()
    output = Path("figures/compression-reconstructions.png")
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def evaluate_compression(
    training: np.ndarray, validation: np.ndarray, test_paths: list[Path]
) -> None:
    from src.autoencoder import image_batches, train_autoencoder, validate_autoencoder

    models = {}
    for budget in COMPRESSION_BUDGETS:
        models[budget] = [
            train_autoencoder(training, validation, epochs=10, output=None, seed=seed, budget=budget)
            for seed in (42, 43, 44)
        ]

    pca, low, step = fit_pca(training)
    test = load_images(test_paths)
    batches = image_batches(test)
    encoded = np.clip(np.rint((pca.transform(test) - low) / step), 0, 255).astype(np.uint8)
    results = []
    for budget, runs in models.items():
        decoded = encoded[:, :budget] * step[:budget] + low[:budget]
        reconstructed = (decoded @ pca.components_[:budget] + pca.mean_).clip(0, 1)
        pca_score = mean_psnr(np.mean((test - reconstructed) ** 2, axis=1))
        scores = []
        for model in runs:
            scored = (slice(None),) * 4
            score, payload, _ = validate_autoencoder(
                model, batches, next(model.parameters()).device, None, scored
            )
            if payload != budget:
                raise RuntimeError(f"Expected a {budget}-byte payload, got {payload}.")
            scores.append(score)
        average, deviation = float(np.mean(scores)), float(np.std(scores, ddof=1))
        results.append((budget, pca_score, average, deviation))
        print(
            f"{budget:3} bytes | Test PCA {pca_score:.2f} dB | "
            f"Test autoencoder {average:.2f} ± {deviation:.2f} dB "
            f"(seeds 42–44: {', '.join(f'{value:.2f}' for value in scores)})",
            flush=True,
        )

    jpeg = evaluate_jpeg(test, split="test")
    save_compression_curve(results, jpeg)


def save_compression_curve(
    results: list[tuple[int, float, float, float]],
    jpeg: list[tuple[float, float]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    budget, pca_psnr, ae_psnr, ae_sd = zip(*results)
    jpeg_size, jpeg_psnr = zip(*jpeg)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(budget, pca_psnr, "o-", label="PCA")
    ax.errorbar(budget, ae_psnr, yerr=ae_sd, fmt="s-", capsize=3, label="Autoencoder")
    ax.plot(jpeg_size, jpeg_psnr, "^-", label="JPEG")
    ax.set(xscale="log", xlabel="Bytes per image (log scale)", ylabel="Mean test PSNR (dB)")
    ax.set_xticks((32, 64, 128, 256, 512, 1024, 2048), labels=("32", "64", "128", "256", "512", "1,024", "2,048"))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    output = Path("figures/compression-test-rate-quality.png")
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}.")


def recognition_sample(test: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    indices = np.sort(np.random.default_rng(42).choice(len(test), 128, replace=False))
    return indices, load_images([test[index] for index in indices])


def evaluate_pca_recognition(train: list[Path], test: list[Path]) -> None:
    from src.recognition import CatRecognizer

    recognizer = CatRecognizer()
    indices, originals = recognition_sample(test)
    pca, low, step = fit_pca(load_images(train))
    scores = pca.transform(originals)
    payloads = np.clip(np.rint((scores - low) / step), 0, 255).astype(np.uint8)

    reference = recognizer.count_recognized(originals)
    print(f"Originals | Top-5 recognition {reference}/{len(originals)} ({reference / len(originals):.2%})", flush=True)

    def report(name: str, pixels: np.ndarray) -> None:
        hits = recognizer.count_recognized(pixels)
        print(
            f"{name} | Top-5 recognition {hits}/{len(pixels)} ({hits / len(pixels):.2%}) "
            f"| Change {(hits - reference) / len(pixels) * 100:+.2f} percentage points",
            flush=True,
        )

    for budget in COMPRESSION_BUDGETS:
        decoded = payloads[:, :budget] * step[:budget] + low[:budget]
        reconstructed = (decoded @ pca.components_[:budget] + pca.mean_).clip(0, 1)
        report(f"PCA compression {budget} bytes", reconstructed)

    for name, region in REPAIR_REGIONS.items():
        observed = np.ones((64, 64), dtype=bool)
        observed[region] = False
        _, _, filled = pca_repair_values(originals, pca, low, step, observed)
        reconstructed = originals.copy()
        reconstructed[:, ~np.repeat(observed.ravel(), 3)] = filled
        report(f"PCA repair {name}", reconstructed)

    reconstructed = originals.copy()
    for group, observed in block_mask_groups(len(test)):
        rows = np.flatnonzero(np.isin(indices, group))
        if rows.size:
            _, _, filled = pca_repair_values(originals[rows], pca, low, step, observed)
            columns = np.flatnonzero(~np.repeat(observed.ravel(), 3))
            reconstructed[np.ix_(rows, columns)] = filled
    report("PCA repair random blocks", reconstructed)
    _, _, reconstructed = pca_repair_values(originals, pca, low, step, None)
    report("PCA repair grayscale", reconstructed)


def jpeg_round_trip(original: np.ndarray, quality: int) -> tuple[int, np.ndarray]:
    rgb = np.rint(original.reshape(64, 64, 3) * 255).astype(np.uint8)
    with BytesIO() as jpeg_file:
        Image.fromarray(rgb).save(jpeg_file, format="JPEG", quality=quality, optimize=True)
        size = jpeg_file.tell()
        jpeg_file.seek(0)
        with Image.open(jpeg_file) as image:
            reconstructed = np.asarray(image.convert("RGB"), dtype=np.float32).ravel() / 255
    return size, reconstructed


def evaluate_model_recognition(
    training: np.ndarray, validation: np.ndarray, test: list[Path]
) -> None:
    from src.autoencoder import train_autoencoder, train_mixed_repair
    from src.recognition import CatRecognizer, reconstruct_with_autoencoder

    recognizer = CatRecognizer()
    compression_models = [
        train_autoencoder(training, validation, epochs=10, output=None, seed=seed)
        for seed in (42, 43, 44)
    ]
    repair_models = train_mixed_repair(training, validation, REPAIR_REGIONS)

    indices, originals = recognition_sample(test)
    reference = recognizer.count_recognized(originals)
    print(f"Originals | Top-5 recognition {reference}/{len(originals)} ({reference / len(originals):.2%})", flush=True)

    def report(name: str, hits: list[int]) -> None:
        rates = np.asarray(hits) / len(originals) * 100
        change = rates.mean() - reference / len(originals) * 100
        spread = f" ± {rates.std(ddof=1):.2f}" if len(hits) > 1 else ""
        print(f"{name} | Top-5 recognition {rates.mean():.2f}{spread}% | "
              f"Change {change:+.2f} percentage points | Counts {hits}", flush=True)

    for quality in (1, 10, 25, 50, 75, 95):
        sizes, pixels = zip(*(jpeg_round_trip(image, quality) for image in originals))
        report(f"JPEG quality {quality} ({np.mean(sizes):.1f} mean bytes)", [recognizer.count_recognized(np.stack(pixels))])

    report("Compression autoencoder (128 bytes)", [
        recognizer.count_recognized(reconstruct_with_autoencoder(model, originals))
        for model in compression_models
    ])

    for name, region in REPAIR_REGIONS.items():
        observed = np.ones((64, 64), dtype=bool)
        observed[region] = False
        report(f"Repair autoencoder {name}", [
            recognizer.count_recognized(reconstruct_with_autoencoder(model, originals, repair=True, observed=observed))
            for model in repair_models
        ])

    block_hits = []
    for model in repair_models:
        reconstructed = np.empty_like(originals)
        for group, observed in block_mask_groups(len(test)):
            rows = np.flatnonzero(np.isin(indices, group))
            if rows.size:
                reconstructed[rows] = reconstruct_with_autoencoder(
                    model, originals[rows], repair=True, observed=observed
                )
        block_hits.append(recognizer.count_recognized(reconstructed))
    report("Repair autoencoder random blocks", block_hits)
    report("Repair autoencoder grayscale", [
        recognizer.count_recognized(reconstruct_with_autoencoder(model, originals, repair=True))
        for model in repair_models
    ])


def evaluate_cat_detection(
    training: np.ndarray, validation: np.ndarray, test: list[Path]
) -> None:
    from sklearn.metrics import roc_auc_score

    from src.detection import (
        autoencoder_errors, detection_model, detection_model_directory, load_noncats, nearest_neighbor_errors,
        save_detection_figure, show_detection_results,
    )

    noncats = load_noncats()
    cat_count = 1000
    indices = np.random.default_rng(42).choice(len(test), cat_count, replace=False)
    images = np.concatenate((load_images([test[index] for index in indices]), noncats))
    labels = np.arange(len(images)) >= cat_count
    cache = detection_model_directory(training, validation)
    pca, low, step = fit_pca(training)
    show_detection_results(labels, "Mean cat", np.mean((images - pca.mean_) ** 2, axis=1))
    show_detection_results(labels, "Nearest neighbor", nearest_neighbor_errors(training, images))
    scores = pca.transform(images)
    payloads = np.clip(np.rint((scores - low) / step), 0, 255).astype(np.uint8)

    for budget in COMPRESSION_BUDGETS:
        decoded = payloads[:, :budget] * step[:budget] + low[:budget]
        reconstruction = (decoded @ pca.components_[:budget] + pca.mean_).clip(0, 1)
        pca_errors = np.mean((images - reconstruction) ** 2, axis=1)
        show_detection_results(labels, f"PCA {budget} bytes", pca_errors)

        runs = []
        for seed in (42, 43, 44):
            model = detection_model(training, validation, cache, budget, seed)
            runs.append(autoencoder_errors(model, images, budget))
        aucs = [roc_auc_score(labels, errors) for errors in runs]
        print(f"Autoencoder {budget} bytes | Cat-versus-non-cat AUROC "
              f"{np.mean(aucs):.3f} ± {np.std(aucs, ddof=1):.3f}", flush=True)
        if budget == 128:
            save_detection_figure(images, cat_count, pca.mean_, pca.components_, pca_errors, runs[0])


def main() -> None:
    parser = ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--autoencoder-pilot", action="store_true")
    mode.add_argument("--train-autoencoder", action="store_true")
    mode.add_argument("--train-center-repair", action="store_true")
    mode.add_argument("--train-half-repair", action="store_true")
    mode.add_argument("--train-mixed-repair", action="store_true")
    mode.add_argument("--evaluate-repair-baselines", action="store_true")
    mode.add_argument("--show-reconstructions", action="store_true")
    mode.add_argument("--evaluate-compression", action="store_true")
    mode.add_argument("--evaluate-recognition", action="store_true")
    mode.add_argument("--evaluate-pca-recognition", action="store_true")
    mode.add_argument("--evaluate-model-recognition", action="store_true")
    mode.add_argument("--evaluate-cat-detection", action="store_true")
    args = parser.parse_args()
    paths = sorted(Path("data/cats").glob("*.jpg"))
    if len(paths) < 400:
        raise SystemExit("Expected the cat-face dataset in data/cats/. See data/README.md.")

    corrected_split = any((
        args.evaluate_repair_baselines, args.train_mixed_repair, args.evaluate_compression,
        args.evaluate_recognition, args.evaluate_pca_recognition, args.evaluate_model_recognition,
        args.evaluate_cat_detection, args.show_reconstructions,
    ))
    if corrected_split:
        paths = unique_images(paths)
    development, test = train_test_split(paths, test_size=0.2, random_state=42)
    train, validation = train_test_split(development, test_size=0.1, random_state=42)
    if args.evaluate_pca_recognition:
        evaluate_pca_recognition(train, test)
        return

    if args.evaluate_recognition:
        from src.recognition import CatRecognizer

        recognizer = CatRecognizer()
        test_pixels = load_images(test)
        print(f"Scoring {len(test):,} original test images using {recognizer.device}.", flush=True)
        hits = recognizer.count_recognized(test_pixels)
        print(f"Originals | ResNet-50 top-5 domestic-cat recognition: {hits / len(test):.2%} ({hits:,}/{len(test):,})")
        return

    originals = load_images(validation)
    if corrected_split:
        print(
            f"Exact-pixel deduplicated split: {len(train):,} training, "
            f"{len(validation):,} validation, and {len(test):,} test images.",
            flush=True,
        )
    if args.show_reconstructions:
        save_reconstructions(load_images(train), originals, test)
        return

    if args.evaluate_cat_detection:
        evaluate_cat_detection(load_images(train), originals, test)
        return

    if args.evaluate_model_recognition:
        evaluate_model_recognition(load_images(train), originals, test)
        return

    if args.evaluate_compression:
        evaluate_compression(load_images(train), originals, test)
        return

    if args.evaluate_repair_baselines:
        evaluate_repair_baselines(load_images(train), originals, test)
        return

    if args.train_mixed_repair:
        from src.autoencoder import image_batches, score_repair_regions, train_mixed_repair

        training = load_images(train)
        models = train_mixed_repair(training, originals, REPAIR_REGIONS)
        pca, low, step = fit_pca(training)
        del training
        test_pixels = load_images(test)
        for name, region in REPAIR_REGIONS.items():
            evaluate_repair(test_pixels, pca, low, step, region, name, split="test")
        test_batches = image_batches(test_pixels)
        scores = [score_repair_regions(model, test_batches, REPAIR_REGIONS) for model in models]
        for name in REPAIR_REGIONS:
            values = [score[name] for score in scores]
            print(f"Autoencoder {name} test PSNR: {np.mean(values):.2f} ± {np.std(values, ddof=1):.2f} dB "
                  f"(mean ± sample SD, seeds 42–44; per-seed values: {', '.join(f'{v:.2f}' for v in values)}).")
        evaluate_additional_damage(test_pixels, pca, low, step, models)
        return
    if any(vars(args).values()):
        from src.autoencoder import train_autoencoder

        training_paths = train[:1024] if args.autoencoder_pilot else train
        training = load_images(training_paths)
        epochs = 5 if args.autoencoder_pilot else 10
        filename = "autoencoder-128-byte-pilot.png" if args.autoencoder_pilot else "autoencoder-128-byte-validation.png"
        hole = None
        if args.train_center_repair:
            filename = "autoencoder-center-repair.png"
            hole = CENTER_HOLE
        elif args.train_half_repair:
            filename = "autoencoder-left-half-repair.png"
            hole = LEFT_HALF_HOLE
        train_autoencoder(
            training, originals, epochs=epochs, output=Path("figures") / filename,
            hole=hole,
        )
        return

    save_sample_grid(paths)
    evaluate_pca(train, originals)
    evaluate_jpeg(originals)
