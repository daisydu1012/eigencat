"""Train and evaluate quantized convolutional autoencoders."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader


class CatAutoencoder(nn.Module):
    def __init__(self, input_channels: int = 3, budget: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, budget),
            nn.Sigmoid(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(budget, 32 * 8 * 8),
            nn.ReLU(),
            nn.Unflatten(1, (32, 8, 8)),
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )


def image_batches(pixels: np.ndarray, *, shuffle: bool = False) -> DataLoader:
    images = torch.from_numpy(pixels.reshape(-1, 64, 64, 3)).permute(0, 3, 1, 2)
    return DataLoader(images, batch_size=64, shuffle=shuffle)


def encoder_input(images: torch.Tensor, observed: torch.Tensor | None) -> torch.Tensor:
    if observed is None:
        return images
    return torch.cat((images * observed, observed.expand(len(images), -1, -1, -1)), dim=1)


def train_autoencoder(
    training: np.ndarray,
    validation: np.ndarray,
    *,
    epochs: int,
    output: Path | None,
    seed: int = 42,
    budget: int = 128,
    hole: tuple[slice, slice] | None = None,
) -> CatAutoencoder:
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    observed = None
    if hole is not None:
        observed = torch.ones((1, 1, 64, 64), device=device)
        observed[(slice(None), slice(None), *hole)] = 0
    scored = (slice(None), slice(None), *(hole or (slice(None), slice(None))))
    model = CatAutoencoder(input_channels=4 if observed is not None else 3, budget=budget).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    batches = image_batches(training, shuffle=True)
    validation_batches = image_batches(validation)
    best_psnr = float("-inf")
    print(f"Training on {len(training):,} images using {device}, seed {seed}, {budget} bytes.", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        for images in batches:
            images = images.to(device)
            latent = model.encoder(encoder_input(images, observed))
            noise = (torch.rand_like(latent) - 0.5) / 255
            reconstruction = model.decoder((latent + noise).clamp(0, 1))
            loss = nn.functional.mse_loss(
                reconstruction[scored], images[scored]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        psnr, payload_bytes, comparison = validate_autoencoder(
            model, validation_batches, device, observed, scored
        )
        metric = "masked-region PSNR" if observed is not None else "PSNR"
        print(f"Epoch {epoch:2}/{epochs} | Validation {metric} {psnr:.2f} dB", flush=True)
        if psnr > best_psnr:
            best_psnr = psnr
            best_epoch = epoch
            best_weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            if output is not None:
                comparison.resize((comparison.width * 4, 256), Image.Resampling.NEAREST).save(output)

    print(f"Autoencoder payload: {payload_bytes} bytes per image.")
    print(f"Best mean {metric} on {len(validation):,} validation images: {best_psnr:.2f} dB (epoch {best_epoch}).")
    if output is not None:
        print(f"Saved {output}.")
    model.load_state_dict(best_weights)
    return model


def validate_autoencoder(
    model: CatAutoencoder,
    batches: DataLoader,
    device: torch.device,
    observed: torch.Tensor | None,
    scored: tuple[slice, ...],
) -> tuple[float, int, Image.Image]:
    model.eval()
    scores = []
    comparison = Image.new("RGB", (192 if observed is not None else 128, 64))
    with torch.inference_mode():
        for index, images in enumerate(batches):
            images = images.to(device)
            inputs = encoder_input(images, observed)
            payload = (model.encoder(inputs) * 255).round().to(torch.uint8)
            reconstruction = model.decoder(payload.to(torch.float32) / 255)
            errors = (images[scored] - reconstruction[scored])
            errors = errors.square().mean(dim=(1, 2, 3))
            scores.append(-10 * errors.log10().cpu())
            if index == 0:
                panels = (images, reconstruction)
                if observed is not None:
                    repaired = torch.where(observed.bool(), images, reconstruction)
                    panels = (images, inputs[:, :3], repaired)
                for column, batch in enumerate(panels):
                    rgb = (batch[0].permute(1, 2, 0) * 255).round().to(torch.uint8).cpu().numpy()
                    comparison.paste(Image.fromarray(rgb), (column * 64, 0))

    return torch.cat(scores).mean().item(), payload[0].nbytes, comparison


def train_mixed_repair(
    training: np.ndarray,
    validation: np.ndarray,
    regions: dict[str, tuple[slice, slice]],
) -> list[CatAutoencoder]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    validation_batches = image_batches(validation)
    models = []
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = CatAutoencoder(input_channels=4).to(device)
        optimizer = torch.optim.Adam(model.parameters())
        batches = image_batches(training, shuffle=True)
        best_score = float("-inf")
        for epoch in range(1, 11):
            model.train()
            for images in batches:
                images = images.to(device)
                inputs, weights = mixed_repair_batch(images, rng, regions)
                latent = model.encoder(inputs)
                noise = (torch.rand_like(latent) - 0.5) / 255
                output = model.decoder((latent + noise).clamp(0, 1))
                squared_error = (output - images).square() * weights
                loss = (squared_error.sum(dim=(1, 2, 3)) / (3 * weights.sum(dim=(1, 2, 3)))).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            scores = score_repair_regions(model, validation_batches, regions)
            selection_score = (scores["center-square"] + (scores["left-half"] + scores["right-half"]) / 2) / 2
            print(f"Seed {seed}, epoch {epoch:2} | Validation selection PSNR {selection_score:.2f} dB", flush=True)
            if selection_score > best_score:
                best_score = selection_score
                best_epoch = epoch
                best_weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        model.load_state_dict(best_weights)
        print(f"Selected epoch {best_epoch} for seed {seed}.", flush=True)
        models.append(model)
    return models


def mixed_repair_batch(
    images: torch.Tensor,
    rng: np.random.Generator,
    regions: dict[str, tuple[slice, slice]],
) -> tuple[torch.Tensor, torch.Tensor]:
    observed = np.ones((len(images), 1, 64, 64), dtype=np.float32)
    damage = rng.integers(0, 4, size=len(images))
    side = rng.integers(0, 2, size=len(images))
    for index, kind in enumerate(damage):
        if kind == 0:
            rows, columns = regions["center-square"]
        elif kind == 1:
            rows, columns = regions["right-half" if side[index] else "left-half"]
        elif kind == 2:
            blocks = rng.choice(64, size=16, replace=False)
            layout = np.ones((8, 8), dtype=np.float32)
            layout.flat[blocks] = 0
            observed[index, 0] = layout.repeat(8, axis=0).repeat(8, axis=1)
            continue
        else:
            observed[index] = 0
            continue
        observed[index, 0, rows, columns] = 0

    mask = torch.from_numpy(observed).to(images.device)
    grayscale = torch.from_numpy(damage == 3).to(images.device).view(-1, 1, 1, 1)
    luma = (images[:, :1] * 0.299 + images[:, 1:2] * 0.587 + images[:, 2:] * 0.114)
    damaged = torch.where(grayscale, luma, images * mask)
    return torch.cat((damaged, mask), dim=1), 1 - mask


def score_repair_regions(
    model: CatAutoencoder,
    batches: DataLoader,
    regions: dict[str, tuple[slice, slice]],
) -> dict[str, float]:
    device = next(model.parameters()).device
    scores = {}
    for name, region in regions.items():
        observed = torch.ones((1, 1, 64, 64), device=device)
        scored = (slice(None), slice(None), *region)
        observed[scored] = 0
        score, size, _ = validate_autoencoder(model, batches, device, observed, scored)
        if size != 128:
            raise RuntimeError(f"Expected a 128-byte payload, got {size}.")
        scores[name] = score
    return scores


def score_additional_damage(
    model: CatAutoencoder,
    pixels: np.ndarray,
    observed: np.ndarray | None,
    *,
    mean_face: np.ndarray | None = None,
) -> float:
    """Score a common block mask, or full-image colorization when no mask is passed."""
    device = next(model.parameters()).device
    if observed is None:
        mask = torch.zeros((1, 1, 64, 64), device=device)
    else:
        mask = torch.as_tensor(observed, dtype=torch.float32, device=device)[None, None]
    missing = 1 - mask
    if mean_face is not None:
        mean_rgb = torch.as_tensor(mean_face.reshape(64, 64, 3), device=device).permute(2, 0, 1)

    model.eval()
    scores = []
    with torch.inference_mode():
        for images in image_batches(pixels):
            images = images.to(device)
            if observed is None:
                gray = images[:, :1] * 0.299 + images[:, 1:2] * 0.587 + images[:, 2:] * 0.114
                inputs = gray.expand(-1, 3, -1, -1)
                if mean_face is None:
                    inputs = torch.cat((inputs, mask.expand(len(images), -1, -1, -1)), dim=1)
            elif mean_face is not None:
                inputs = images * mask + mean_rgb * missing
            else:
                inputs = encoder_input(images, mask)
            payload = (model.encoder(inputs) * 255).round().to(torch.uint8)
            reconstruction = model.decoder(payload.to(torch.float32) / 255)
            errors = ((images - reconstruction).square() * missing).sum(dim=(1, 2, 3))
            scores.append(-10 * (errors / (3 * missing.sum())).log10().cpu())
    return torch.cat(scores).mean().item()
