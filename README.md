# Eigencats 2

Can a convolutional autoencoder compress and repair cat faces better than principal component analysis (PCA) at the same byte budget? On the deduplicated test split, PCA led at all four compression budgets, while the 128-byte mixed-mask autoencoder led on the center square and both missing halves.

**Split correction.** An exact-pixel audit found that 1,905 of the original 3,150 test images had an identical RGB image in training. The original experiments below are exploratory. The held-out compression, mixed-mask, and repair-baseline commands remove pixel-identical images before splitting.

## The question

PCA represents an image as a weighted sum of common patterns learned from training faces. A convolutional autoencoder can learn nonlinear patterns that might help it fill in missing features. I want to see whether that helps more with repairing a face than with compressing a complete image.

## Data and methods

The dataset contains 15,747 cropped 64 × 64 RGB cat faces. Pose, lighting, and framing vary. I used a fixed split with 11,337 training images, 1,260 validation images, and 3,150 reserved test images. [Dataset source and download instructions](data/README.md)

- **Compression.** PCA stores one quantized byte per coefficient at budgets of 32, 64, 128, and 256 bytes. The convolutional autoencoder stores 128 quantized bottleneck values, one byte each. Both methods assume the decoder already has the trained model and quantization settings. JPEG is a practical reference measured in complete file bytes, including headers.
- **Repair.** I remove either a 16 × 16 center square or the left half of the face. The mean-cat baseline fills it with pixels from the average training face. PCA estimates its coefficients from visible pixels using ridge regression with a fixed penalty of 0.01 and quantizes the coefficients to 128 bytes. The repair autoencoder receives a damaged RGB image and a mask channel and learns to reconstruct the missing pixels through a 128-byte bottleneck.
- **Scoring.** I calculate PSNR for each image and average those scores over the validation split. Higher PSNR means lower pixel error. Compression uses all pixels, and repair uses only the missing region.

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

The repair autoencoder led PCA by 2.42 dB. Each autoencoder score comes from a single ten-epoch training run, with the best epoch selected on validation PSNR.

![Four cats shown as originals, damaged inputs, mean-cat repairs, and PCA repairs](figures/center-square-repair.png)

*Figure 2. Each row shows the original, the masked input, the mean-cat fill, and PCA repair.*

![Original cat face, center-masked input, and autoencoder repair](figures/autoencoder-center-repair.png)

*Figure 3. The repair autoencoder fills the center square while keeping the visible pixels.*

### Left-half repair

| Method | Mean validation PSNR inside the missing half |
| --- | ---: |
| Mean cat | 12.75 dB |
| PCA | 12.93 dB |
| Repair autoencoder | 16.28 dB |

The repair autoencoder led PCA by 3.35 dB when the left half was missing. This validation run used a fixed left-half mask for training and evaluation. The following experiment tests whether a single model trained on different kinds of damage can reproduce this advantage.

![Original cat face, left-half masked input, and autoencoder repair](figures/autoencoder-left-half-repair.png)

*Figure 4. The original, masked input, and repaired image show how the model fills the missing half.*

### Repair on the original split

I trained one 128-byte repair autoencoder per seed on a mix of center squares, left and right halves, random 8 × 8 blocks covering 25% of an image, and grayscale inputs. I selected each checkpoint by averaging the center-square validation PSNR and the mean of the two half-face validation scores. All three seeds selected epoch 10 before evaluation on 3,150 held-out images.

| Missing region | Mean cat | PCA | Mixed-mask autoencoder |
| --- | ---: | ---: | ---: |
| Center square | 12.41 dB | 17.78 dB | **19.08 ± 0.14 dB** |
| Left half | 12.65 dB | 12.82 dB | **15.78 ± 0.07 dB** |
| Right half | 12.63 dB | 12.83 dB | **15.62 ± 0.23 dB** |
| Random blocks | 12.61 dB | **19.32 dB** | 18.00 ± 0.07 dB |
| Grayscale input | 12.54 dB | **19.39 dB** | 18.04 ± 0.28 dB |

The autoencoder scores are means and sample standard deviations across seeds 42–44. The autoencoder scored higher for the center and both halves, and PCA scored higher for random blocks and grayscale. The PCA ridge penalty stayed at 0.01. The exact-pixel overlap prevents using these scores to establish the proposed repair criterion.

For the random-block evaluation, I assigned each test image to one of 16 seeded masks shared by all methods. Each mask removes exactly 25% of the image, and PSNR uses only the missing pixels. For grayscale, PCA fits coefficients from the observed luminance and reconstructs RGB. PSNR uses the entire RGB image.

### Repair results after exact deduplication

I kept one image per exact RGB pixel array, leaving 9,303 distinct images. The new split has 6,697 training images, 745 validation images, and 1,861 test images. Nearest neighbor selects the training image closest on the visible RGB pixels, or on luminance for grayscale, and copies its corresponding RGB values. The 128-byte compression autoencoder was trained on complete images and receives mean-filled or grayscale inputs at repair time. Its scores report the mean and sample standard deviation across three seeds selected on clean-image validation PSNR.

| Damage | Mean cat | PCA | Nearest neighbor | Compression autoencoder | Mixed-mask autoencoder |
| --- | ---: | ---: | ---: | ---: | ---: |
| Center square | 12.54 dB | 17.87 dB | 16.14 dB | 13.59 ± 0.15 dB | **18.77 ± 0.21 dB** |
| Left half | 12.74 dB | 12.79 dB | 13.67 dB | 12.88 ± 0.01 dB | **15.58 ± 0.10 dB** |
| Right half | 12.70 dB | 12.76 dB | 13.75 dB | 12.83 ± 0.03 dB | **15.54 ± 0.08 dB** |
| Random blocks | 12.69 dB | **19.13 dB** | 15.51 dB | 14.92 ± 0.12 dB | 17.57 ± 0.11 dB |
| Grayscale input | 12.61 dB | **19.44 dB** | 15.56 dB | 19.33 ± 0.12 dB | 17.79 ± 0.25 dB |

The mixed-mask autoencoder used seeds 42–44 and selected epochs 10, 9, and 10 on validation. Its scores show the mean and sample standard deviation across seeds. It beat PCA by 0.90 dB on the center square and by 2.79 and 2.78 dB on the left and right halves, meeting the proposed large-hole repair criterion. It also beat nearest neighbor on both halves. PCA led the random-block and grayscale cases with the ridge penalty fixed at 0.01.

### Compression results after exact deduplication

I trained three convolutional autoencoders per budget for ten epochs, selecting each checkpoint by mean validation PSNR. All methods were scored on the same 1,861 test images. Autoencoder results report the mean and sample standard deviation across seeds 42–44.

| Bytes per image | PCA | Compression autoencoder |
| ---: | ---: | ---: |
| 32 | **19.90 dB** | 16.72 ± 3.57 dB |
| 64 | **21.30 dB** | 19.32 ± 0.29 dB |
| 128 | **22.76 dB** | 19.49 ± 0.15 dB |
| 256 | **24.27 dB** | 20.06 ± 0.31 dB |

PCA led at all four budgets, so the autoencoder missed the proposed compression criterion. One 32-byte seed scored 12.60 dB, while the other two scored 18.66 and 18.89 dB. The smallest JPEG setting averaged 348.4 bytes and scored 19.85 dB. JPEG quality 10 averaged 511.2 bytes for 24.40 dB, close to what PCA reached at 256 bytes.

![Mean held-out PSNR versus bytes for PCA, the convolutional autoencoder, and JPEG](figures/compression-test-rate-quality.png)

*Figure 5. JPEG points use measured mean file sizes. Autoencoder error bars show one sample standard deviation across the three seeds.*

## Reproduce the analysis

From the repository root, place the images in `data/cats/` and activate a Python 3.12 virtual environment. [Dataset instructions](data/README.md)

```sh
python -m pip install -r requirements.txt
python run.py
python run.py --train-autoencoder
python run.py --train-center-repair
python run.py --train-half-repair
python run.py --train-mixed-repair
python run.py --evaluate-repair-baselines
python run.py --evaluate-compression
```

The default command prints the PCA and JPEG compression scores and the mean-cat and PCA repair scores. It writes the sample grid, PCA reconstructions, and baseline repair grids to `figures/`. The single-task training commands print validation PSNR by epoch and save best-epoch previews. The mixed-repair command trains three seeds, selects epochs on validation, and evaluates the selected models on the held-out images. The repair-baselines command evaluates nearest-neighbor fill and three compression autoencoders on the same damage cases. The reported training runs used the CPU.

## AI use

I used Codex for local setup, implementation, validation runs, and drafting this report. [AI usage log](AI_USAGE.md)
