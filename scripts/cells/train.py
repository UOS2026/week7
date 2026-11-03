# STEP 8: TRAIN DCGAN
# Baseline implementation. Training settings and update schedule are editable.
# Same alternating update as the baseline (D on real + detached fake, then G with "real" targets);
# batches come from the GPU tensor of STEP 3b (shuffled every epoch, drop_last), and the epoch-end
# validation FID (STEP 7b) is logged for the raw and, if enabled, the EMA Generator.
# Optional (STEP 1/7): DiffAugment on every Discriminator input and a lazy R1 penalty on real images.
import time

history = {k: [] for k in ("epoch", "loss_d", "loss_g", "d_real", "d_fake", "lr_g", "lr_d",
                           "val_fid", "val_fid_ema", "time_s")}
iter_loss_d, iter_loss_g = [], []
best = {"val_fid": float("inf"), "epoch": None, "G": None, "D": None}
N_TRAIN = train_uint8.size(0)
real_targets = torch.full((BATCH_SIZE,), REAL_LABEL, device=device)
gen_targets = torch.ones(BATCH_SIZE, device=device)
fake_targets = torch.zeros(BATCH_SIZE, device=device)
t_start = time.time()

for epoch in range(NUM_EPOCHS):
    model_G.train()
    model_D.train()
    stats = torch.zeros(STEPS_PER_EPOCH, 4, device=device)   # loss_d, loss_g, D(x), D(G(z))
    g_updates = torch.zeros(STEPS_PER_EPOCH, device=device)
    lr_now = (optimizer_G.param_groups[0]["lr"], optimizer_D.param_groups[0]["lr"])
    perm = torch.randperm(N_TRAIN, device=device)

    for it in range(STEPS_PER_EPOCH):
        real_images = train_uint8[perm[it * BATCH_SIZE:(it + 1) * BATCH_SIZE]].float().div_(127.5).sub_(1.0)
        if AUG_HFLIP:
            flip = torch.rand(BATCH_SIZE, 1, 1, 1, device=device) < 0.5
            real_images = torch.where(flip, real_images.flip(3), real_images)
        noise = torch.randn(BATCH_SIZE, Z_SIZE, 1, 1, device=device)

        # (1) Discriminator update — the fake batch is detached, so no gradient reaches G.
        optimizer_D.zero_grad(set_to_none=True)
        generated_images = model_G(noise)
        real_input = diff_augment(real_images)
        r1_step = R1_GAMMA > 0 and it % R1_EVERY == 0
        if r1_step:                         # same forward as model_D, keeping the logit for the penalty
            real_input.requires_grad_(True)
            real_logits = d_logits(real_input).view(-1)
            real_scores = torch.sigmoid(real_logits)
        else:
            real_scores = model_D(real_input).view(-1)
        fake_scores = model_D(diff_augment(generated_images.detach())).view(-1)
        loss_d = criterion(real_scores, real_targets) + criterion(fake_scores, fake_targets)
        if r1_step:                         # R1: 0.5 * gamma * E||grad_x logit D(x)||^2 on real images
            grad, = torch.autograd.grad(real_logits.sum(), real_input, create_graph=True)
            (loss_d + 0.5 * R1_GAMMA * R1_EVERY * grad.square().sum((1, 2, 3)).mean()).backward()
        else:
            loss_d.backward()
        optimizer_D.step()
        stats[it, 0] = loss_d.detach()
        stats[it, 2] = real_scores.detach().mean()
        stats[it, 3] = fake_scores.detach().mean()

        # (2) Generator update — D is only evaluated; optimizer_G changes G's parameters alone.
        if (it + 1) % D_STEPS == 0:
            for g_step in range(G_STEPS):
                if g_step > 0:
                    generated_images = model_G(torch.randn(BATCH_SIZE, Z_SIZE, 1, 1, device=device))
                optimizer_G.zero_grad(set_to_none=True)
                generator_scores = model_D(diff_augment(generated_images)).view(-1)
                loss_g = criterion(generator_scores, gen_targets)
                loss_g.backward()
                optimizer_G.step()
            stats[it, 1] = loss_g.detach()
            g_updates[it] = 1.0
            if model_G_ema is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(list(model_G_ema.parameters()), list(model_G.parameters()),
                                         1.0 - EMA_DECAY)
        scheduler_G.step()
        scheduler_D.step()

    stats = stats.cpu()
    g_mask = g_updates.cpu().bool()
    iter_loss_d.extend(stats[:, 0].tolist())
    iter_loss_g.extend(stats[g_mask, 1].tolist())
    avg_d = float(stats[:, 0].mean())
    avg_g = float(stats[g_mask, 1].mean())
    train_loss_D.append(avg_d)
    train_loss_G.append(avg_g)

    if model_G_ema is not None:                                  # BatchNorm running statistics
        for b_ema, b in zip(model_G_ema.buffers(), model_G.buffers()):
            b_ema.copy_(b)

    val = val_ema = None
    if FID_EVERY and ((epoch + 1) % FID_EVERY == 0 or epoch + 1 == NUM_EPOCHS):
        val = validation_fid(model_G)
        if model_G_ema is not None:
            val_ema = validation_fid(model_G_ema)
        submitted = val_ema if (model_G_ema is not None and SUBMIT_EMA) else val
        if submitted < best["val_fid"]:
            g_source = model_G_ema if (model_G_ema is not None and SUBMIT_EMA) else model_G
            best = {"val_fid": submitted, "epoch": epoch + 1,
                    "G": {k: v.detach().cpu().clone() for k, v in g_source.state_dict().items()},
                    "D": {k: v.detach().cpu().clone() for k, v in model_D.state_dict().items()}}

    for key, value in zip(history, (epoch + 1, avg_d, avg_g, float(stats[:, 2].mean()), float(stats[:, 3].mean()),
                                    lr_now[0], lr_now[1], val, val_ema, round(time.time() - t_start))):
        history[key].append(value)
    fid_text = "" if val is None else f" | val FID {val:.2f}" + ("" if val_ema is None else f" (EMA {val_ema:.2f})")
    print(f"Epoch {epoch + 1:3d}/{NUM_EPOCHS} | Loss_D: {avg_d:.4f} | Loss_G: {avg_g:.4f} | "
          f"D(x) {history['d_real'][-1]:.3f} | D(G(z)) {history['d_fake'][-1]:.3f}{fid_text} | "
          f"{time.time() - t_start:.0f}s", flush=True)

assert len(train_loss_G) == NUM_EPOCHS and len(train_loss_D) == NUM_EPOCHS

# Generator handed to the FINAL FID cell: last or best-validation epoch, EMA weights if enabled.
if SELECT == "best":
    assert best["G"] is not None, "SELECT='best' needs FID_EVERY > 0"
    model_G.load_state_dict(best["G"])
    model_D.load_state_dict(best["D"])
    selected_epoch = best["epoch"]
else:
    assert SELECT == "last"
    if model_G_ema is not None and SUBMIT_EMA:
        model_G.load_state_dict(model_G_ema.state_dict())
    selected_epoch = NUM_EPOCHS
if BN_RECALIBRATE:
    recalibrate_bn(model_G)
selected_val_fid = validation_fid(model_G) if FID_EVERY else None
print(f"Selected Generator: epoch {selected_epoch} ({SELECT}"
      f"{', EMA weights' if model_G_ema is not None and SUBMIT_EMA else ''})"
      + ("" if selected_val_fid is None else f" | validation FID {selected_val_fid:.2f}"))
