# AI Lab Week 7 - DCGAN Face Generation

CelebA face generation with the assignment's fixed five-block DCGAN Generator and Discriminator. The notebooks preserve the model architecture and instructor-provided Final FID evaluation cell.

## Results through v3

| Run | Epochs | G learning rate | D learning rate | Final D loss | Final G loss | Results |
|---|---:|---:|---:|---:|---:|---|
| v1 | 100 | 0.0002 | 0.0002 | 0.1038 | 6.7199 | [Notebook](results/AILAB_w7_v1.ipynb) |
| v2 | 200 | 0.0002 | 0.0002 | 0.0976 | 7.6191 | [Notebook](results/AILAB_w7_v2.ipynb) |
| v3 | 200 | 0.0002 | 0.0001 | 0.1163 | 6.7353 | [Notebook](results/AILAB_w7_v3.ipynb) |

All runs use batch size 128, Adam with betas (0.5, 0.999), Xavier uniform initialization, and training seed 42. Training alternates one Discriminator update and one Generator update per batch.

Extending training to 200 epochs in v2 did not resolve the loss imbalance, and the fixed 16-image grid showed conspicuously repeated face patterns. V3 lowers only the Discriminator learning rate; its grid shows less obvious repetition, although blur and localized distortions remain. These observations do not establish a definitive ranking of overall image quality, and GAN losses are not direct quality metrics.

**Final FID has not been evaluated in v1-v3.** The fixed protocol compares 5,000 real CelebA images with 5,000 generated images using seed 42 and 2048-dimensional Inception features. Since the real reference images come from the training dataset, this is an in-sample distribution comparison, not a held-out Test score.

## Files

| Path | Contents |
|---|---|
| `scripts/` | Original assignment and runnable v1-v3 notebooks |
| `results/` | Executed v1-v3 notebooks with loss curves, generated faces, and Results Reports |

Only results through v3 are included. Dataset files and model checkpoints are not uploaded.
