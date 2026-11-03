# STEP 7: DEFINE THE TRAINING OBJECTIVE AND OPTIMIZERS
# EDITABLE — you may experiment with other training settings.
def init_dcgan_(model):
    """Radford et al. (2016) initialization: conv weights N(0, 0.02), BatchNorm gamma N(1, 0.02), beta 0."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, 0.02)
            nn.init.zeros_(m.bias)


if WEIGHT_INIT == "dcgan":
    init_dcgan_(model_G)
    init_dcgan_(model_D)
else:
    assert WEIGHT_INIT == "xavier"      # already applied by the provided conv2d()/upconv2d() helpers

if LOSS == "bce":
    criterion = nn.BCELoss()
elif LOSS == "lsgan":
    criterion = nn.MSELoss()            # least-squares GAN loss on D's Sigmoid probability
else:
    raise ValueError(f"unknown LOSS {LOSS!r}")

LR_G = LEARNING_RATE
LR_D_EFFECTIVE = LEARNING_RATE if LR_D is None else LR_D
optimizer_G = torch.optim.Adam(
    model_G.parameters(), lr=LR_G, betas=(BETA1, BETA2)
)
optimizer_D = torch.optim.Adam(
    model_D.parameters(), lr=LR_D_EFFECTIVE, betas=(BETA1, BETA2)
)

STEPS_PER_EPOCH = len(train_uint8) // BATCH_SIZE          # drop_last=True, as in train_loader
if STEPS_PER_EPOCH_LIMIT:
    STEPS_PER_EPOCH = min(STEPS_PER_EPOCH, STEPS_PER_EPOCH_LIMIT)
TOTAL_STEPS = NUM_EPOCHS * STEPS_PER_EPOCH
DECAY_STEPS = LR_DECAY_EPOCHS * STEPS_PER_EPOCH


def lr_factor(step):
    """Learning-rate multiplier after `step` optimizer steps (same schedule for G and D)."""
    if LR_SCHEDULE == "constant":
        return 1.0
    if LR_SCHEDULE == "linear":                           # constant, then linear decay to 0
        return min(1.0, (TOTAL_STEPS - step) / max(1, DECAY_STEPS))
    if LR_SCHEDULE == "cosine":
        return 0.5 * (1.0 + np.cos(np.pi * min(step, TOTAL_STEPS) / TOTAL_STEPS))
    raise ValueError(f"unknown LR_SCHEDULE {LR_SCHEDULE!r}")


scheduler_G = torch.optim.lr_scheduler.LambdaLR(optimizer_G, lr_factor)
scheduler_D = torch.optim.lr_scheduler.LambdaLR(optimizer_D, lr_factor)

DIFF_AUG_POLICY = [p for p in DIFF_AUG.split(",") if p]
assert set(DIFF_AUG_POLICY) <= {"color", "translation", "cutout"}, DIFF_AUG


def diff_augment(x):
    """DiffAugment (Zhao et al., 2020): random differentiable transforms on every Discriminator input.

    Real and generated images are both augmented, in the D and the G update, so D never sees an
    un-augmented image and G is still pushed towards the un-augmented data (no leaking).
    Images are in [-1, 1]; each transform draws one random value per image.
    """
    if not DIFF_AUG_POLICY:
        return x
    n, c, h, w = x.shape
    rand = lambda: torch.rand(n, 1, 1, 1, device=x.device)
    if "color" in DIFF_AUG_POLICY:
        x = x + (rand() - 0.5)                                                   # brightness
        mean = x.mean(1, keepdim=True)
        x = (x - mean) * (2 * rand()) + mean                                     # saturation
        mean = x.mean((1, 2, 3), keepdim=True)
        x = (x - mean) * (rand() + 0.5) + mean                                   # contrast
    if "translation" in DIFF_AUG_POLICY:                 # shift by up to 1/8 of the size, zero fill
        s = h // 8
        rows = torch.arange(h, device=x.device) + torch.randint(-s, s + 1, (n, 1), device=x.device)
        cols = torch.arange(w, device=x.device) + torch.randint(-s, s + 1, (n, 1), device=x.device)
        x = x.gather(2, rows.clamp(0, h - 1)[:, None, :, None].expand(n, c, h, w))
        x = x.gather(3, cols.clamp(0, w - 1)[:, None, None, :].expand(n, c, h, w))
        x = x * (((rows >= 0) & (rows < h))[:, None, :, None] & ((cols >= 0) & (cols < w))[:, None, None, :])
    if "cutout" in DIFF_AUG_POLICY:                      # zero a random (h/2 x w/2) square
        dr = torch.arange(h, device=x.device) - torch.randint(0, h, (n, 1), device=x.device)
        dc = torch.arange(w, device=x.device) - torch.randint(0, w, (n, 1), device=x.device)
        inside = ((dr >= -(h // 4)) & (dr < h // 4))[:, :, None] & ((dc >= -(w // 4)) & (dc < w // 4))[:, None, :]
        x = x * (~inside)[:, None]
    return x


assert isinstance(model_D.block5[-1], nn.Sigmoid)


def d_logits(images):
    """Discriminator output before its final Sigmoid (same layers, used for the R1 penalty)."""
    x = images
    for block in (model_D.block1, model_D.block2, model_D.block3, model_D.block4):
        x = block(x)
    return model_D.block5[:-1](x)


# Exponential moving average of the Generator weights (does not affect training itself).
model_G_ema = None
if EMA_DECAY > 0:
    model_G_ema = copy.deepcopy(model_G).eval()
    model_G_ema.requires_grad_(False)

train_loss_G = []
train_loss_D = []
