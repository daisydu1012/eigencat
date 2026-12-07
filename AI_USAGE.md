# AI use

I used OpenAI Codex to help set up, implement, and document Eigencats. I asked it to keep the course repository structure and to ask before downloading data or pushing to GitHub.

## Setup and first results

I asked Codex to create a local Python 3.12 virtual environment, help me select the interpreter in VS Code, and prepare a preview of the 64 × 64 cat faces. I confirmed that my terminal pointed to the project interpreter, viewed the preview, and reproduced the initial PCA run myself. It printed a 128-byte payload and 21.00 dB PSNR for one validation image.

## Experiments and split correction

I used Codex to implement the comparisons in my proposal and run them in stages. I questioned the poor first autoencoder reconstruction. We kept the small run as a check that quantized encoding and decoding worked, then trained on the full training subset and monitored validation PSNR.

The nearest-neighbor baseline returned infinite mean PSNR on the original split. Codex audited the decoded RGB pixels and found identical training copies for 1,905 of the 3,150 test images. We removed exact duplicates before splitting and reran the main comparisons. I chose validation PSNR as the checkpoint selection criterion and used Codex to apply it. Codex also checked the payload sizes and verified the nearest-neighbor scores against a brute-force calculation on a small example.

## Reporting decisions

Codex helped summarize PSNR, ResNet-50 top-five recognition, and cat-or-not AUROC. We kept the lower autoencoder compression scores and the variation across seeds in the report. The recognition comparison uses a matched 128-image sample, and the detection experiment compares cats and non-cats from different sources. I used Codex to document these limits and write the reproduction commands.
