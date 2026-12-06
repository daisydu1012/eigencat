"""Train and evaluate the 128-byte convolutional autoencoder."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader


class CatAutoencoder(nn.Module):
    def __init__(self, input_channels: int = 3) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.Sigmoid(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(128, 32 * 8 * 8),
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
    output: Path,
    hole: slice | None = None,
) -> None:
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    observed = None
    if hole is not None:
        observed = torch.ones((1, 1, 64, 64), device=device)
        observed[:, :, hole, hole] = 0
    scored = hole if hole is not None else slice(None)
    model = CatAutoencoder(input_channels=4 if observed is not None else 3).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    batches = image_batches(training, shuffle=True)
    validation_batches = image_batches(validation)
    best_psnr = float("-inf")
    print(f"Training on {len(training):,} images using {device}, seed 42.", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        for images in batches:
            images = images.to(device)
            latent = model.encoder(encoder_input(images, observed))
            noise = (torch.rand_like(latent) - 0.5) / 255
            reconstruction = model.decoder((latent + noise).clamp(0, 1))
            loss = nn.functional.mse_loss(
                reconstruction[:, :, scored, scored], images[:, :, scored, scored]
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
            comparison.resize((comparison.width * 4, 256), Image.Resampling.NEAREST).save(output)

    print(f"Autoencoder payload: {payload_bytes} bytes per image.")
    print(f"Best mean {metric} on {len(validation):,} validation images: {best_psnr:.2f} dB (epoch {best_epoch}).")
    print(f"Saved {output}.")


def validate_autoencoder(
    model: CatAutoencoder,
    batches: DataLoader,
    device: torch.device,
    observed: torch.Tensor | None,
    scored: slice,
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
            errors = (images[:, :, scored, scored] - reconstruction[:, :, scored, scored])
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
