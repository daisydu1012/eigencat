# Data

Eigencats uses Spandan Tiwari's [Cats faces 64x64 dataset](https://www.kaggle.com/datasets/spandan2/cats-faces-64x64-for-generative-models) on Kaggle. The archive downloaded on December 5, 2026 contained 15,747 JPEGs and a byte-identical nested copy. Each observation is one cropped cat-face image. The analysis reads 64 × 64 images and converts them to RGB.

1. Download the ZIP from the Kaggle dataset page.
2. From the repository root, extract the top-level JPEGs into `data/cats/`. The command below assumes the archive is named `cats.zip` in the repository root.

```sh
unzip cats.zip 'cats/*.jpg' -x 'cats/cats/*' -d data
```

The analysis reads `data/cats/*.jpg`. Git ignores this directory. Crops vary in pose and lighting, and the results describe the faces in this collection.

## Optional recognition weights

For the ResNet-50 recognition experiment, download the [TorchVision ImageNet-1K V2 weights](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) to `data/resnet50-11ad3fa6.pth`. The recognition command reads the local file.

## AFHQ for cat-or-not detection

Download the [original AFHQ archive](https://www.dropbox.com/s/t9l9o3vsx2jai3z/afhq.zip?dl=1) from Yunjey Choi, Youngjung Uh, Jaejun Yoo, and Jung-Woo Ha's StarGAN v2 project. NAVER Corporation publishes the dataset under CC BY-NC 4.0. [Dataset documentation and license](https://github.com/clovaai/stargan-v2#animal-faces-hq-dataset-afhq)

From the repository root, extract the dog and wildlife JPEGs from the downloaded `afhq.zip`:

```sh
unzip afhq.zip 'afhq/*/dog/*.jpg' 'afhq/*/wild/*.jpg' -d data
```

The evaluation takes a 50-image window from each tenth of the sorted file list, using seed 42, for a total of 500 dog and 500 wildlife images. It resizes them to 64 × 64 RGB using Lanczos resampling. AFHQ images are used only for detection evaluation. Git ignores the extracted images and locally cached model weights.
