# Eigencats

Can a convolutional autoencoder compress and repair cat faces better than principal component analysis (PCA) at the same byte budget? On the deduplicated test split, PCA led at all four compression budgets, while the 128-byte mixed-mask autoencoder led on the center square and both missing halves.

## The question

PCA represents an image as a weighted sum of common patterns learned from training faces. A convolutional autoencoder can learn nonlinear patterns that might help it recover missing features. I tested whether that helps more with repairing a face than with compressing a complete image. I also tested whether reconstruction error can distinguish domestic-cat faces from dogs and wildlife.

## Data and methods

The source contains 15,747 cropped 64 × 64 RGB cat faces with variation in pose, lighting, and framing. In the original split, 1,905 of 3,150 test images had an identical RGB image in training. I removed exact duplicates before splitting, leaving 9,303 distinct images. The corrected split contains 6,697 training, 745 validation, and 1,861 test images. The initial runs helped verify the pipeline, and the reported comparisons below use the corrected split. [Dataset source and download instructions](data/README.md)

- **Compression.** PCA stores one quantized byte per coefficient. The convolutional autoencoder stores one quantized byte per bottleneck value. Both use budgets of 32, 64, 128, and 256 bytes and assume the decoder already has the trained model and quantization settings. JPEG sizes include the complete file and its headers.
- **Repair.** I remove a 16 × 16 center square, either half of the face, or 16 randomly chosen 8 × 8 blocks. I also test grayscale colorization. Mean-cat fill uses the average training face, and nearest neighbor copies pixels from the closest training face based on the visible RGB pixels or luminance. PCA fits 128 coefficients from the observed pixels or luminance with a fixed ridge penalty of 0.01. The mixed-mask autoencoder receives a damaged image and a mask channel and learns to fill missing regions through a 128-byte bottleneck. The compression autoencoder receives mean-filled or grayscale images at repair time.
- **Scoring.** I average per-image PSNR on the test set. Higher PSNR means lower pixel error. I score all pixels for compression and grayscale, and only the missing pixels for spatial repair. Each test image uses the same block mask across methods, drawn from 16 seeded masks that each cover 25% of the image.

## What I found

### Compression

I trained three convolutional autoencoders per budget for ten epochs, selecting each checkpoint by mean validation PSNR. All methods were scored on the same 1,861 test images. Autoencoder results report the mean and sample standard deviation across seeds 42–44.

| Bytes per image | PCA | Compression autoencoder |
| ---: | ---: | ---: |
| 32 | **19.90 dB** | 16.72 ± 3.57 dB |
| 64 | **21.30 dB** | 19.32 ± 0.29 dB |
| 128 | **22.76 dB** | 19.49 ± 0.15 dB |
| 256 | **24.27 dB** | 20.06 ± 0.31 dB |

PCA led at all four budgets, so the autoencoder missed the proposed compression criterion. One 32-byte seed scored 12.60 dB, while the other two scored 18.66 and 18.89 dB. The smallest JPEG setting averaged 348.4 bytes and scored 19.85 dB. JPEG quality 10 averaged 511.2 bytes for 24.40 dB, close to what PCA reached at 256 bytes.

![Mean held-out PSNR versus bytes for PCA, the convolutional autoencoder, and JPEG](figures/compression-test-rate-quality.png)

*Figure 1. JPEG points use measured mean file sizes. Autoencoder error bars show one sample standard deviation across the three seeds.*

![Four original test cats beside PCA and autoencoder reconstructions at 32, 128, and 256 bytes](figures/compression-reconstructions.png)

*Figure 2. Each row follows one of the first four cats in the deduplicated test split. In the first row, the forehead stripes become clearer as PCA goes from 32 to 256 bytes. The autoencoder preserves the broad light and dark areas but blurs the stripes at all three budgets. The autoencoder examples use seed 42.*

### Repair

| Damage | Mean cat | PCA | Nearest neighbor | Compression autoencoder | Mixed-mask autoencoder |
| --- | ---: | ---: | ---: | ---: | ---: |
| Center square | 12.54 dB | 17.87 dB | 16.14 dB | 13.59 ± 0.15 dB | **18.77 ± 0.21 dB** |
| Left half | 12.74 dB | 12.79 dB | 13.67 dB | 12.88 ± 0.01 dB | **15.58 ± 0.10 dB** |
| Right half | 12.70 dB | 12.76 dB | 13.75 dB | 12.83 ± 0.03 dB | **15.54 ± 0.08 dB** |
| Random blocks | 12.69 dB | **19.13 dB** | 15.51 dB | 14.92 ± 0.12 dB | 17.57 ± 0.11 dB |
| Grayscale input | 12.61 dB | **19.44 dB** | 15.56 dB | 19.33 ± 0.12 dB | 17.79 ± 0.25 dB |

The mixed-mask autoencoder used seeds 42–44 and selected epochs 10, 9, and 10 on validation. Its scores show the mean and sample standard deviation across seeds. It beat PCA by 0.90 dB on the center square and by 2.79 and 2.78 dB on the left and right halves, meeting the proposed large-hole repair criterion. It also beat nearest neighbor on both halves. PCA led the random-block and grayscale cases with the ridge penalty fixed at 0.01.

![Original cat face, center-masked input, and autoencoder repair from a pilot run](figures/autoencoder-center-repair.png)

*Figure 3. This example shows the center-hole repair pipeline from the exploratory single-mask run on the original split.*

### Recognition reference

TorchVision's ImageNet-1K V2 ResNet-50 recognized 1,833 of the 1,861 original test images (98.50%). An image counts as recognized when one of five domestic-cat classes appears among its top five predictions. The 64 × 64 originals use the weights' standard preprocessing. This rate is the reference for measuring how much recognition survives compression and repair.

For an exploratory paired PCA comparison, I randomly selected 128 images from the deduplicated test split using seed 42. ResNet-50 recognized 122 of those originals (95.31%). Each reconstruction was scored on the same 128 images.

| PCA output | Top-5 domestic-cat recognition |
| --- | ---: |
| Compression, 32 bytes | 122/128 (95.31%) |
| Compression, 64 bytes | 124/128 (96.88%) |
| Compression, 128 bytes | 124/128 (96.88%) |
| Compression, 256 bytes | 122/128 (95.31%) |
| Center-square repair | 122/128 (95.31%) |
| Left-half repair | 126/128 (98.44%) |
| Right-half repair | 124/128 (96.88%) |
| Random-block repair | 124/128 (96.88%) |
| Grayscale colorization | 125/128 (97.66%) |

PCA matched or exceeded the original recognition count in this sample. The largest difference was four images, so these results are descriptive.

| JPEG quality | Mean file size | Top-5 domestic-cat recognition |
| ---: | ---: | ---: |
| 1 | 350.0 bytes | 0/128 (0.00%) |
| 10 | 514.3 bytes | 60/128 (46.88%) |
| 25 | 742.4 bytes | 110/128 (85.94%) |
| 50 | 1,021.6 bytes | 117/128 (91.41%) |
| 75 | 1,408.1 bytes | 117/128 (91.41%) |
| 95 | 2,759.6 bytes | 121/128 (94.53%) |

| 128-byte autoencoder output | Top-5 recognition, mean ± sample SD across seeds |
| --- | ---: |
| Compression | 11.72 ± 0.00% |
| Center-square repair | 92.97 ± 0.78% |
| Left-half repair | 80.73 ± 0.90% |
| Right-half repair | 82.29 ± 1.19% |
| Random-block repair | 69.53 ± 2.07% |
| Grayscale colorization | 9.11 ± 4.30% |

The compression autoencoder recognized 15 of 128 faces in each seed, compared with 124 of 128 for PCA at 128 bytes. The mixed-mask autoencoder led on large-hole PSNR, while PCA retained more top-five recognition on this sample. Autoencoder recognition was evaluated at 128 bytes.

### Cat-or-not detection

I compared 1,000 cats from the deduplicated test split with 500 AFHQ dogs and 500 AFHQ wildlife faces. The training split contained only cat images. Higher reconstruction MSE was evidence for the non-cat class. The mean-cat and nearest-neighbor baselines used squared pixel distance to the mean training face and closest training face, respectively. [AFHQ source and sampling](data/README.md#afhq-for-cat-or-not-detection)

| Bytes per image | PCA AUROC | Compression autoencoder AUROC |
| ---: | ---: | ---: |
| 32 | 0.852 | 0.701 ± 0.184 |
| 64 | **0.859** | 0.807 ± 0.011 |
| 128 | 0.853 | 0.795 ± 0.006 |
| 256 | 0.838 | 0.810 ± 0.015 |

Mean cat scored 0.492 AUROC and nearest neighbor scored 0.784. PCA exceeded the proposed 0.80 target at each budget. Autoencoder values are means and sample standard deviations across seeds 42–44. Cat and non-cat images came from different collections, so differences in cropping, resolution history, or image quality may contribute to the scores.

![Mean cat, eight PCA components, reconstruction error histograms, and the three highest-error test cats](figures/cat-detection.png)

*Figure 4. Reconstruction errors at 128 bytes. The autoencoder histogram shows seed 42. The three cat images have the highest PCA reconstruction errors among the sampled test cats.*

## Reproduce the analysis

From the repository root, place the images in `data/cats/` and activate a Python 3.12 virtual environment. [Dataset instructions](data/README.md)

```sh
python -m pip install -r requirements.txt
python run.py --evaluate-compression
python run.py --evaluate-repair-baselines
python run.py --train-mixed-repair
python run.py --evaluate-recognition
python run.py --evaluate-pca-recognition
python run.py --evaluate-model-recognition
python run.py --evaluate-cat-detection
```

The compression and detection commands write their figures to `figures/`. The recognition commands require [local ResNet-50 weights](data/README.md#optional-recognition-weights), and the detection command requires [AFHQ dog and wildlife images](data/README.md#afhq-for-cat-or-not-detection). The reported runs used the CPU.

Run `python run.py --show-reconstructions` to recreate Figure 2. This reuses cached compression models from the detection experiment or trains them if needed.

To recreate the exploratory center-square preview in Figure 3, run `python run.py --train-center-repair`. Running `python run.py` without arguments reproduces the exploratory PCA, JPEG, and baseline repair runs on the original split.

## AI use

I used Codex for local setup, implementation, validation runs, and drafting this report. [AI usage log](AI_USAGE.md)
