"""Evaluate reconstruction-error scores for domestic-cat detection."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.autoencoder import CatAutoencoder, image_batches, train_autoencoder


NONCAT_DIRECTORIES = (("dog", 500), ("wild", 500))


def sample_afhq_paths(paths: list, count: int, rng: np.random.Generator) -> list:
    if len(paths) == count:
        return paths
    # Select one window from each tenth of the sorted archive index.
    selected = []
    for group, size in zip(np.array_split(np.arange(len(paths)), 10), np.array_split(np.arange(count), 10)):
        start = int(rng.integers(group[0], group[-1] - len(size) + 2))
        selected.extend(paths[start:start + len(size)])
    return selected


def load_noncats() -> np.ndarray:
    rng = np.random.default_rng(42)
    samples = []
    for category, count in NONCAT_DIRECTORIES:
        directory = Path("data/afhq")
        paths = sorted(directory.glob(f"*/{category}/*.jpg"))
        if len(paths) < count:
            raise SystemExit(f"Expected at least {count} AFHQ {category} images below {directory}. See data/README.md.")
        for path in sample_afhq_paths(paths, count, rng):
            with Image.open(path) as image:
                resized = image.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
                samples.append(np.asarray(resized, dtype=np.float32).ravel() / 255)
    return np.stack(samples)


def detection_model_directory(training: np.ndarray, validation: np.ndarray) -> Path:
    digest = sha256(Path(__file__).with_name("autoencoder.py").read_bytes())
    for pixels in (training, validation):
        digest.update(str(pixels.shape).encode())
        digest.update(memoryview(pixels).cast("B"))
    return Path("data/detection_models") / digest.hexdigest()


def detection_model(
    training: np.ndarray, validation: np.ndarray, cache: Path, budget: int, seed: int
) -> CatAutoencoder:
    checkpoint = cache / f"{budget}-bytes-seed-{seed}.pth"
    if checkpoint.is_file():
        model = CatAutoencoder(budget=budget)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return model

    model = train_autoencoder(training, validation, epochs=10, output=None, seed=seed, budget=budget)
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, delete=False) as pending:
        staged = Path(pending.name)
    try:
        torch.save(model.state_dict(), staged)
        staged.replace(checkpoint)
    finally:
        staged.unlink(missing_ok=True)
    return model


def nearest_neighbor_errors(training: np.ndarray, images: np.ndarray) -> np.ndarray:
    reference_norms = np.einsum("ij,ij->i", training, training)
    scores = np.empty(len(images), dtype=np.float32)
    for start in range(0, len(images), 128):
        rows = slice(start, start + 128)
        batch = images[rows]
        distances = batch @ training.T
        distances *= -2
        distances += reference_norms
        nearest = distances.argmin(axis=1)
        scores[rows] = np.mean((batch - training[nearest]) ** 2, axis=1)
    return scores


@torch.inference_mode()
def autoencoder_errors(model: CatAutoencoder, images: np.ndarray, budget: int) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    scores = []
    for batch in image_batches(images):
        batch = batch.to(device)
        payload = (model.encoder(batch) * 255).round().to(torch.uint8)
        if payload[0].nbytes != budget:
            raise RuntimeError(f"Expected {budget} bytes per image.")
        reconstructed = model.decoder(payload.to(torch.float32) / 255)
        scores.append((batch - reconstructed).square().mean(dim=(1, 2, 3)).cpu().numpy())
    return np.concatenate(scores)


def show_detection_results(labels: np.ndarray, name: str, scores: np.ndarray) -> float:
    auc = roc_auc_score(labels, scores)
    print(f"{name} | Cat-versus-non-cat AUROC {auc:.3f}", flush=True)
    return auc


def save_detection_figure(
    images: np.ndarray,
    cat_count: int,
    mean_face: np.ndarray,
    components: np.ndarray,
    pca_scores: np.ndarray,
    ae_scores: np.ndarray,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(11, 6), layout="constrained")
    grid = fig.add_gridspec(3, 7)
    for index, pixels in enumerate((mean_face, *components[:8])):
        ax = fig.add_subplot(grid[index // 3, index % 3])
        if index:
            amplitude = np.abs(pixels).max()
            pixels = pixels / (2 * amplitude) + 0.5
        ax.imshow(pixels.reshape(64, 64, 3).clip(0, 1))
        ax.set_title("Mean cat" if index == 0 else f"PC {index}", fontsize=9)
        ax.axis("off")

    labels = np.arange(len(images)) >= cat_count
    for row, (name, scores) in enumerate((("PCA", pca_scores), ("Autoencoder, seed 42", ae_scores))):
        ax = fig.add_subplot(grid[row, 3:])
        edges = np.histogram_bin_edges(scores, bins=28)
        ax.hist(scores[~labels], bins=edges, alpha=0.65, label="Cats")
        ax.hist(scores[labels], bins=edges, alpha=0.65, label="Dogs and wildlife")
        ax.set(title=f"{name} · AUROC {roc_auc_score(labels, scores):.3f}", xlabel="Reconstruction MSE", ylabel="Images")
        ax.legend(fontsize=8)

    for column, index in enumerate(np.argsort(pca_scores[:cat_count])[-3:][::-1], start=3):
        ax = fig.add_subplot(grid[2, column])
        ax.imshow(images[index].reshape(64, 64, 3))
        ax.set_title(f"PCA MSE {pca_scores[index]:.3f}", fontsize=8)
        ax.axis("off")

    output = Path("figures/cat-detection.png")
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}.")
