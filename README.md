# Eigencats

Can a convolutional autoencoder compress and repair cat faces better than principal component analysis (PCA) using the same number of bytes? After I removed duplicate images, PCA did better at all four compression sizes. The 128-byte mixed-mask autoencoder did better at filling in a missing center square or either half of a face.

## The question

PCA reconstructs a cat face by combining patterns it learns from the training images. I thought a convolutional autoencoder might do better because it can learn more complex relationships between facial features. I wanted to see whether that helped more with filling in missing parts of a face or with compressing the whole picture. I also tested whether the models made larger reconstruction errors on dogs and wildlife than on domestic cats.

## Data and methods

I started with 15,747 cropped 64 × 64 RGB cat faces with different poses, lighting, and framing. In my first split, 1,905 of the 3,150 test images (60.5%) had an identical copy in the training set. I removed exact duplicates before splitting the data again. That left 9,303 unique images, with 6,697 for training, 745 for validation, and 1,861 for testing. I used the early runs to check that the code worked. All the comparisons below use the new split. [Dataset source and download instructions](data/README.md)

- **Compression.** I gave both models 32, 64, 128, or 256 bytes per image. PCA saves one weight for each pattern it uses. The autoencoder saves the values from its smallest layer, called the bottleneck. I rounded each weight or value to one of 256 levels so it fit in one byte. Both methods assume the decoder already has the trained model and knows how to convert the bytes back into values. For JPEG, I counted the whole file, including its headers.
- **Repair.** I covered a 16 × 16 square in the center, hid the left or right half, or removed 16 randomly chosen 8 × 8 blocks. I also tested how well each method could add color back to a grayscale image.
  - **Mean cat** fills missing pixels with the average training face. **Nearest neighbor** copies them from the training face that most closely matches the visible pixels or grayscale brightness.
  - **PCA** estimates 128 weights from the visible pixels or brightness values using ridge regression with a fixed penalty of 0.01.
  - The **mixed-mask autoencoder** learns to fill in missing areas using a 128-byte bottleneck. It receives the damaged image and a mask showing which pixels are missing. For the **compression autoencoder**, I filled the holes with pixels from the average cat or gave it the grayscale image for colorization.
- **Scoring.** I calculated peak signal-to-noise ratio (PSNR) for each test image and averaged the scores. Higher PSNR means less pixel error. I scored the whole image for compression and colorization. When I covered part of a face, I scored only the missing pixels. For random blocks, I used 16 masks generated with a fixed random seed. Each covered 25% of the image, and every method got the same mask for a given cat.

## What I found

### Compression

For each compression size, I trained the autoencoder three times for ten epochs each, using random seeds 42–44. For each run, I kept the version with the highest average validation PSNR. I tested every method on the same 1,861 images. The autoencoder results show the mean and sample standard deviation across the three runs.

| Bytes per image | PCA | Compression autoencoder |
| ---: | ---: | ---: |
| 32 | **19.90 dB** | 16.72 ± 3.57 dB |
| 64 | **21.30 dB** | 19.32 ± 0.29 dB |
| 128 | **22.76 dB** | 19.49 ± 0.15 dB |
| 256 | **24.27 dB** | 20.06 ± 0.31 dB |

PCA scored higher at all four sizes, so the autoencoder fell short of my compression goal. At 128 bytes, PCA led by 3.27 dB. The 32-byte autoencoder results varied the most across runs. One run scored 12.60 dB, while the other two scored 18.66 and 18.89 dB.

The smallest JPEG setting averaged 348.4 bytes and scored 19.85 dB. At quality 10, JPEG averaged 511.2 bytes and scored 24.40 dB, close to PCA’s score at 256 bytes.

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

The mixed-mask autoencoder met my goal for repairing large gaps. It beat PCA by 0.90 dB on the center square, 2.79 dB on the left half, and 2.78 dB on the right half. It also beat nearest neighbor on both halves. PCA did best when the missing blocks were scattered across the face and when the task was to add color. I kept the PCA ridge penalty at 0.01 throughout.

For the mixed-mask autoencoder, the best validation scores came at epochs 10, 9, and 10 for seeds 42–44, respectively. The table shows the mean and sample standard deviation across runs.

![Original cat face, center-masked input, and autoencoder repair from a pilot run](figures/autoencoder-center-repair.png)

*Figure 3. From left to right, the original cat, the image with its center covered, and the repaired image. This early run used the original split and an autoencoder trained only on center squares.*

### Recognition reference

I used TorchVision’s ResNet-50 with ImageNet-1K V2 weights to check whether the images still looked like cats to a classifier. I counted a match if any of five domestic-cat classes appeared in its top five predictions. With the standard preprocessing for these weights, ResNet-50 recognized 1,833 of the 1,861 original 64 × 64 test images (98.50%).

To compare the originals with their reconstructions, I randomly chose 128 test images from the new split using seed 42. ResNet-50 recognized 122 of those originals (95.31%). I used the same 128 cats for every comparison below.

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

ResNet-50 recognized at least as many cats after each PCA reconstruction as it did in the originals. The biggest difference was just four images, so I wouldn’t conclude that PCA improves recognition from this sample alone.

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

At 128 bytes, ResNet-50 recognized 124 of 128 PCA reconstructions and only 15 of 128 compression autoencoder reconstructions in each run. I tested autoencoder recognition only at 128 bytes.

For large gaps, the mixed-mask autoencoder got closer to the original pixels, but ResNet-50 recognized more of the PCA repairs. For example, when the left half was missing, the mixed-mask autoencoder scored 15.58 dB compared with PCA’s 12.79 dB. Yet ResNet-50 recognized 80.73% of the mixed-mask repairs on average, compared with 98.44% for PCA.

### Cat-or-not detection

I compared 1,000 cats from the new test split with 500 AFHQ dogs and 500 AFHQ wildlife faces. Since the models trained only on cats, I expected them to make larger errors on other animals. I used the mean squared error (MSE) between each image and its reconstruction to score how likely it was to be a non-cat. For the two baselines, I measured squared pixel distance to the average training face and the closest training face. [AFHQ source and sampling](data/README.md#afhq-for-cat-or-not-detection)

AUROC measures how well these scores separate cats from other animals. A score of 0.5 means chance, and 1.0 means perfect separation.

| Bytes per image | PCA AUROC | Compression autoencoder AUROC |
| ---: | ---: | ---: |
| 32 | 0.852 | 0.701 ± 0.184 |
| 64 | **0.859** | 0.807 ± 0.011 |
| 128 | 0.853 | 0.795 ± 0.006 |
| 256 | 0.838 | 0.810 ± 0.015 |

PCA beat my 0.80 AUROC target at every size and did best at 64 bytes (0.859). Mean cat scored 0.492 and nearest neighbor scored 0.784. The autoencoder scores show the mean and sample standard deviation across seeds 42–44.

One limitation is that the cats and the other animals came from different datasets. Differences in cropping, resizing, or image quality could have made the groups easier to tell apart.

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

I used Codex for local setup, implementation, validation runs, and creating outline for this report. [AI usage log](AI_USAGE.md)
