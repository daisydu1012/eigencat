# Eigencats 2

Can a convolutional autoencoder compress and repair cat faces better than principal component analysis (PCA) at the same byte budget? On the validation set, PCA led at 128-byte compression. An autoencoder trained to repair a missing center square led on that repair task.

## The question

PCA represents an image as a weighted sum of common patterns learned from training faces. A convolutional autoencoder can learn nonlinear patterns that might help it fill in missing features. I want to see whether that helps more with repairing a face than with compressing a complete image.

## Data and methods

The dataset contains 15,747 cropped 64 × 64 RGB cat faces. Pose, lighting, and framing vary. I used a fixed split with 11,337 training images, 1,260 validation images, and 3,150 reserved test images. [Dataset source and download instructions](data/README.md)

- **Compression.** PCA stores one quantized byte per coefficient at budgets of 32, 64, 128, and 256 bytes. The convolutional autoencoder stores 128 quantized bottleneck values, one byte each. Both methods assume the decoder already has the trained model and quantization settings. JPEG is a practical reference measured in complete file bytes, including headers.
- **Repair.** I remove a 16 × 16 center square. The mean-cat baseline fills it with pixels from the average training face. PCA estimates its coefficients from visible pixels using ridge regression with a fixed penalty of 0.01 and quantizes the coefficients to 128 bytes. The repair autoencoder receives a damaged RGB image and a mask channel and learns to reconstruct the missing pixels through a 128-byte bottleneck.
- **Scoring.** I calculate PSNR for each image and average those scores over the validation split. Higher PSNR means lower pixel error. Compression uses all pixels, and repair uses only the missing square.

## What I found

### Compression

| Method | Bytes per image | Mean validation PSNR |
| --- | ---: | ---: |
| PCA | 32 | 19.74 dB |
| PCA | 64 | 21.12 dB |
| PCA | 128 | 22.58 dB |
| PCA | 256 | 24.11 dB |
| Convolutional autoencoder | 128 | 19.75 dB |
| JPEG, quality 1 | 349.3 on average | 19.70 dB |
| JPEG, quality 10 | 515.4 on average | 24.16 dB |

PCA gained 4.37 dB from 32 to 256 bytes. JPEG quality 10 gave similar mean PSNR to 256-byte PCA at about twice the mean size. At 128 bytes, PCA led the autoencoder by 2.83 dB in this validation run.

![One original face and four PCA reconstructions](figures/pca-validation-reconstructions.png)

*Figure 1. The original is followed by PCA reconstructions at 32, 64, 128, and 256 bytes.*

### Center-square repair

| Method | Mean validation PSNR inside the hole |
| --- | ---: |
| Mean cat | 12.36 dB |
| PCA | 17.71 dB |
| Repair autoencoder | 20.13 dB |

The repair autoencoder led PCA by 2.42 dB. Both autoencoder scores in this report come from a single ten-epoch training run per task, with the best epoch selected on validation PSNR. The next comparison is the missing half-face mask. The three-seed evaluation and held-out test results are still pending.

![Four cats shown as originals, damaged inputs, mean-cat repairs, and PCA repairs](figures/center-square-repair.png)

*Figure 2. Each row shows the original, the masked input, the mean-cat fill, and PCA repair.*

![Original cat face, center-masked input, and autoencoder repair](figures/autoencoder-center-repair.png)

*Figure 3. The repair autoencoder fills the center square while keeping the visible pixels.*

## Reproduce the analysis

From the repository root, place the images in `data/cats/` and activate a Python 3.12 virtual environment. [Dataset instructions](data/README.md)

```sh
python -m pip install -r requirements.txt
python run.py
python run.py --train-autoencoder
python run.py --train-center-repair
```

The default command prints the PCA and JPEG compression scores and the mean-cat and PCA repair scores. It writes the sample grid, PCA reconstructions, and baseline repair grid to `figures/`. Each training command prints validation PSNR by epoch and saves a best-epoch preview in the same directory. The reported training runs used the CPU.

## AI use

I used Codex for local setup, implementation, validation runs, and drafting this report. [AI usage log](AI_USAGE.md)
