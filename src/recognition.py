"""Measure top-five ImageNet cat recognition on 64 × 64 RGB images."""

from pathlib import Path

import numpy as np
import torch
from torchvision.models import ResNet50_Weights, resnet50

from src.autoencoder import image_batches


DOMESTIC_CAT_CLASSES = {"tabby", "tiger cat", "Persian cat", "Siamese cat", "Egyptian cat"}


class CatRecognizer:
    def __init__(self) -> None:
        weights = ResNet50_Weights.IMAGENET1K_V2
        checkpoint = Path("data") / weights.url.rsplit("/", 1)[-1]
        if not checkpoint.is_file():
            raise SystemExit(f"Missing ResNet-50 weights at {checkpoint}. See data/README.md.")
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(4)
        self.model = resnet50(weights=None)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()
        self.preprocess = weights.transforms()
        categories = weights.meta["categories"]
        self.cat_indices = torch.tensor(
            [categories.index(name) for name in sorted(DOMESTIC_CAT_CLASSES)], device=self.device
        )

    @torch.inference_mode()
    def count_recognized(self, pixels: np.ndarray) -> int:
        """Count images with at least one domestic-cat class in the top five."""
        hits = 0
        for images in image_batches(pixels):
            logits = self.model(self.preprocess(images.to(self.device)))
            top_five = logits.topk(5, dim=1).indices
            matches = (top_five[:, :, None] == self.cat_indices).any(dim=(1, 2))
            hits += matches.sum().item()
        return hits


@torch.inference_mode()
def reconstruct_with_autoencoder(
    model: torch.nn.Module,
    pixels: np.ndarray,
    *,
    budget: int = 128,
    repair: bool = False,
    observed: np.ndarray | None = None,
) -> np.ndarray:
    """Decode quantized payloads and preserve observed RGB pixels for repair."""
    from src.autoencoder import encoder_input

    model.eval()
    device = next(model.parameters()).device
    if observed is not None:
        mask = torch.as_tensor(observed, dtype=torch.float32, device=device)[None, None]
    else:
        mask = torch.zeros((1, 1, 64, 64), device=device)
    outputs = []
    for images in image_batches(pixels):
        images = images.to(device)
        inputs = images
        if repair and observed is None:
            gray = images[:, :1] * 0.299 + images[:, 1:2] * 0.587 + images[:, 2:] * 0.114
            inputs = torch.cat((gray.expand(-1, 3, -1, -1), mask.expand(len(images), -1, -1, -1)), dim=1)
        elif repair:
            inputs = encoder_input(images, mask)

        payload = (model.encoder(inputs) * 255).round().to(torch.uint8)
        if payload[0].nbytes != budget:
            raise RuntimeError(f"Expected a {budget}-byte autoencoder payload.")
        reconstructed = model.decoder(payload.to(torch.float32) / 255)
        if repair and observed is not None:
            reconstructed = torch.where(mask.bool(), images, reconstructed)
        outputs.append(reconstructed.permute(0, 2, 3, 1).cpu().numpy().reshape(len(images), -1))
    return np.concatenate(outputs)
