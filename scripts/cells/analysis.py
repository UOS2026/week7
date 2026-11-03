# STEP 10b (added): VALIDATION-ONLY ANALYSIS — training curves, latent interpolation, nearest neighbours
import json


def moving_average(values, width=200):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < width:
        return np.arange(1, len(values) + 1), values
    kernel = np.ones(width) / width
    return np.arange(width, len(values) + 1), np.convolve(values, kernel, mode="valid")


epochs = np.array(history["epoch"])
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
for values, label in ((iter_loss_d, "Discriminator"), (iter_loss_g, "Generator")):
    x, y = moving_average(values)
    axes[0].plot(x * len(iter_loss_d) / max(1, len(values)) / STEPS_PER_EPOCH, y, label=label)
axes[0].set(xlabel="Epoch", ylabel="BCE loss (moving average, 200 iterations)", title="Per-iteration loss")
axes[1].plot(epochs, history["d_real"], "o-", ms=3, label="D(x), real")
axes[1].plot(epochs, history["d_fake"], "o-", ms=3, label="D(G(z)), fake (before D step)")
axes[1].set(xlabel="Epoch", ylabel="Mean Discriminator output", title="Discriminator outputs", ylim=(0, 1))
fid_epochs = [e for e, v in zip(epochs, history["val_fid"]) if v is not None]
if fid_epochs:
    axes[2].plot(fid_epochs, [v for v in history["val_fid"] if v is not None], "o-", ms=3, label="Generator")
    if any(v is not None for v in history["val_fid_ema"]):
        axes[2].plot(fid_epochs, [v for v in history["val_fid_ema"] if v is not None], "o-", ms=3,
                     label=f"EMA Generator ({EMA_DECAY})")
    axes[2].axvline(selected_epoch, color="gray", ls="--", lw=1, label=f"selected (epoch {selected_epoch})")
    axes[2].set_yscale("log")
    axes[2].set(xlabel="Epoch", ylabel="Validation FID (log scale)", title="Validation FID (lower is better)")
for ax in axes:
    ax.grid(alpha=0.2)
    ax.legend()
plt.tight_layout()
plt.show()

valid = [(e, v) for e, v in zip(history["epoch"], history["val_fid"]) if v is not None]
if valid:
    e_min, v_min = min(valid, key=lambda t: t[1])
    print(f"Validation FID (raw G): first {valid[0][1]:.2f} @ epoch {valid[0][0]}, "
          f"best {v_min:.2f} @ epoch {e_min}, last {valid[-1][1]:.2f} @ epoch {valid[-1][0]}")
    ema = [(e, v) for e, v in zip(history["epoch"], history["val_fid_ema"]) if v is not None]
    if ema:
        e_min, v_min = min(ema, key=lambda t: t[1])
        print(f"Validation FID (EMA G): best {v_min:.2f} @ epoch {e_min}, last {ema[-1][1]:.2f}")
print(f"Selected Generator: epoch {selected_epoch}, validation FID {selected_val_fid}")
with open("w7_history.json", "w") as f:
    json.dump({"history": history, "selected_epoch": selected_epoch, "selected_val_fid": selected_val_fid,
               "iter_loss_d": iter_loss_d, "iter_loss_g": iter_loss_g}, f)

# Latent interpolation (spherical) between pairs of fixed latent vectors.
model_G.eval()
rng = torch.Generator().manual_seed(7)
z_pairs = torch.randn(6, 2, Z_SIZE, generator=rng)
steps = torch.linspace(0, 1, 10)
rows = []
for z0, z1 in z_pairs:
    omega = torch.arccos((z0 / z0.norm()).dot(z1 / z1.norm()).clamp(-1, 1))
    rows += [(torch.sin((1 - t) * omega) * z0 + torch.sin(t * omega) * z1) / torch.sin(omega) for t in steps]
with torch.no_grad():
    interpolation = model_G(torch.stack(rows).view(-1, Z_SIZE, 1, 1).to(device)).cpu()
plt.figure(figsize=(12, 7.5))
plt.axis("off")
plt.title("Latent interpolation (each row: slerp from z0 to z1)")
plt.imshow(torchvision.utils.make_grid((interpolation + 1) / 2, nrow=10, padding=2).permute(1, 2, 0).numpy())
plt.show()

# Nearest training neighbour (pixel L2 at 64x64) of eight generated faces from STEP 10.
with torch.no_grad():
    queries = model_G(visual_noise[:8]).view(8, -1)
    best_d = torch.full((8,), float("inf"), device=device)
    best_i = torch.zeros(8, dtype=torch.long, device=device)
    for start in range(0, len(train_uint8), 16384):
        chunk = train_uint8[start:start + 16384].float().div_(127.5).sub_(1.0).view(-1, queries.size(1))
        dist = chunk.pow(2).sum(1, keepdim=True) - 2 * chunk @ queries.T + queries.pow(2).sum(1)
        d, i = dist.min(0)
        better = d < best_d
        best_d = torch.where(better, d, best_d)
        best_i = torch.where(better, i + start, best_i)
    neighbours = train_uint8[best_i].float().div(127.5).sub(1.0).cpu()
model_G.train()
pair_grid = torchvision.utils.make_grid((torch.cat([queries.view(8, 3, 64, 64).cpu(), neighbours]) + 1) / 2,
                                        nrow=8, padding=2)
plt.figure(figsize=(12, 3.4))
plt.axis("off")
plt.title("Top: generated faces (STEP 10, first 8) | Bottom: nearest CelebA training image (pixel L2)")
plt.imshow(pair_grid.clamp(0, 1).permute(1, 2, 0).numpy())
plt.show()
rms = (best_d.clamp_min(0) / queries.size(1)).sqrt().cpu()
print("RMS pixel distance to the nearest training image ([-1, 1] scale):", [round(float(v), 3) for v in rms])
