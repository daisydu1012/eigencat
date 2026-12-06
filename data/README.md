# Data

Eigencats 2 uses Spandan Tiwari's [Cats faces 64x64 dataset](https://www.kaggle.com/datasets/spandan2/cats-faces-64x64-for-generative-models) on Kaggle. The archive downloaded on December 5, 2026 contained 15,747 JPEGs and a byte-identical nested copy. Each observation is one cropped cat-face image. The analysis reads 64 × 64 images and converts them to RGB.

1. Download the ZIP from the Kaggle dataset page.
2. From the repository root, extract the top-level JPEGs into `data/cats/`. The command below assumes the archive is named `cats.zip` in the repository root.

```sh
unzip cats.zip 'cats/*.jpg' -x 'cats/cats/*' -d data
```

The analysis reads `data/cats/*.jpg`. Git ignores this directory. Crops vary in pose and lighting, and the results describe the faces in this collection.
