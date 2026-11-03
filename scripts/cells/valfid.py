# STEP 7b (added): VALIDATION FID — used only to monitor training and to choose settings/epochs.
# Same metric as the final cell (TorchMetrics FID, Inception-v3 2048-d, uint8 RGB in [0, 255],
# eval-mode Generator), but with its OWN data: 5,000 real faces drawn with VAL_FID_SEED from the
# images that the FINAL FID cell does NOT use (its FID_SEED = 42 subset is excluded), and 5,000
# fixed latent vectors from VAL_FID_SEED. The final reference images and noise are never used here.
try:
    from torchmetrics.image.fid import FrechetInceptionDistance
except ImportError:
    get_ipython().run_line_magic("pip", "-q install torchmetrics torch-fidelity")
    from torchmetrics.image.fid import FrechetInceptionDistance

VAL_FID_NUM_IMAGES = 5000
VAL_FID_SEED = 2026
VAL_FID_BATCH = 250

_final_reference = torch.zeros(len(train_dataset), dtype=torch.bool)
_final_reference[torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(42))[:5000]] = True
_pool = torch.nonzero(~_final_reference).view(-1)
val_fid_indices = _pool[torch.randperm(len(_pool), generator=torch.Generator().manual_seed(VAL_FID_SEED))
                        [:VAL_FID_NUM_IMAGES]]
assert not _final_reference[val_fid_indices].any()
val_fid_noise = torch.randn(VAL_FID_NUM_IMAGES, Z_SIZE, 1, 1,
                            generator=torch.Generator().manual_seed(VAL_FID_SEED))

# Inception-v3 runs in float32 here (the final cell's set_dtype(float64) also moves the network to
# float64, which is ~50x slower on this GPU); the feature statistics are still accumulated in float64.
val_fid_metric = FrechetInceptionDistance(feature=2048, normalize=False, reset_real_features=False).to(device)
assert val_fid_metric.real_features_cov_sum.dtype == torch.float64
for k in range(0, VAL_FID_NUM_IMAGES, VAL_FID_BATCH):     # cached pixels == FID_REFERENCE_TRANSFORM
    val_fid_metric.update(train_uint8[val_fid_indices[k:k + VAL_FID_BATCH].to(device)], real=True)


@torch.no_grad()
def recalibrate_bn(generator, num_batches=100, seed=0):
    """Re-estimate the BatchNorm running mean/var of `generator` for its current weights
    (cumulative average over num_batches x BATCH_SIZE latent vectors, train-mode statistics)."""
    bns = [m for m in generator.modules() if isinstance(m, nn.BatchNorm2d)]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    was_training = generator.training
    generator.train()
    rng = torch.Generator().manual_seed(seed)
    for _ in range(num_batches):
        generator(torch.randn(BATCH_SIZE, Z_SIZE, 1, 1, generator=rng).to(device))
    for m, momentum in zip(bns, momenta):
        m.momentum = momentum
    generator.train(was_training)


def to_uint8(images):
    return ((images.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)


@torch.no_grad()
def validation_fid(generator):
    g = copy.deepcopy(generator)
    if BN_RECALIBRATE:
        recalibrate_bn(g)
    g.eval()
    val_fid_metric.reset()                                 # keeps the real-image statistics
    for k in range(0, VAL_FID_NUM_IMAGES, VAL_FID_BATCH):
        val_fid_metric.update(to_uint8(g(val_fid_noise[k:k + VAL_FID_BATCH].to(device))), real=False)
    return float(val_fid_metric.compute().item())


print(f"Validation FID: {VAL_FID_NUM_IMAGES:,} real faces (disjoint from the final FID reference set) "
      f"vs {VAL_FID_NUM_IMAGES:,} generated faces, seed {VAL_FID_SEED}")
print(f"Validation FID of the untrained Generator: {validation_fid(model_G):.2f}")
