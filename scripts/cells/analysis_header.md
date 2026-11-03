### 5.1 Additional Analysis (added, validation only)

These cells only read the training history and the final Generator; they run **before** the FINAL FID cell and do not use its reference images or latent noise.

- **Training curves:** per-iteration Generator/Discriminator loss, the mean Discriminator outputs $D(x)$ and $D(G(z))$, and the validation FID of Section 4.1b for every epoch.
- **Latent interpolation:** spherical interpolation between latent vectors, to see whether the Generator maps nearby $z$ to smoothly changing faces.
- **Nearest training neighbours:** the closest CelebA training image (pixel L2 distance at 64 × 64) to each generated face, as a memorization check.
