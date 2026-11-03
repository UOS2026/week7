"""Check that the validation FID (Inception in float32) matches the float64 setting of the final cell.

Uses only the validation images/noise of STEP 7b (never the FINAL FID reference subset or its noise).
Usage (UBAI, in ~/ailab_w7, GPU node): python fid_dtype_check.py results/<run>_G.pt [...]
"""
import sys, time

import torch
import torch.nn as nn
from torchmetrics.image.fid import FrechetInceptionDistance

Z_SIZE, GFC, NUM_CHANNELS, BATCH_SIZE = 100, 64, 3, 128
device = torch.device('cuda')


def upconv2d(cin, cout, k, s, p, act, batch_norm=True):
    layers = [nn.ConvTranspose2d(cin, cout, k, s, p, bias=False)]
    if batch_norm:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.ReLU(inplace=True) if act == 'ReLU' else nn.Tanh())
    return nn.Sequential(*layers)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = upconv2d(Z_SIZE, GFC * 8, 4, 1, 0, 'ReLU')
        self.block2 = upconv2d(GFC * 8, GFC * 4, 4, 2, 1, 'ReLU')
        self.block3 = upconv2d(GFC * 4, GFC * 2, 4, 2, 1, 'ReLU')
        self.block4 = upconv2d(GFC * 2, GFC, 4, 2, 1, 'ReLU')
        self.block5 = upconv2d(GFC, NUM_CHANNELS, 4, 2, 1, 'Tanh', batch_norm=False)

    def forward(self, z):
        x = z.view(z.size(0), Z_SIZE, 1, 1)
        for b in (self.block1, self.block2, self.block3, self.block4, self.block5):
            x = b(x)
        return x


data = torch.load('dataset/cache/celeba64_uint8.pt')
n = len(data)
final_ref = torch.zeros(n, dtype=torch.bool)
final_ref[torch.randperm(n, generator=torch.Generator().manual_seed(42))[:5000]] = True
pool = torch.nonzero(~final_ref).view(-1)
val_idx = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(2026))[:5000]]
noise = torch.randn(5000, Z_SIZE, 1, 1, generator=torch.Generator().manual_seed(2026))
real = data[val_idx]

metrics = {}
for name, dtype in (('float32', None), ('float64', torch.float64)):
    m = FrechetInceptionDistance(feature=2048, normalize=False, reset_real_features=False)
    if dtype is not None:
        m = m.set_dtype(dtype)
    m = m.to(device)
    for k in range(0, 5000, 250):
        m.update(real[k:k + 250].to(device), real=True)
    metrics[name] = m

for path in sys.argv[1:]:
    g = Generator().to(device)
    g.load_state_dict(torch.load(path, map_location=device))
    g.eval()
    with torch.no_grad():
        fake = torch.cat([((g(noise[k:k + 250].to(device)).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
                          for k in range(0, 5000, 250)])
    out = []
    for name, m in metrics.items():
        t0 = time.time()
        m.reset()
        for k in range(0, 5000, 250):
            m.update(fake[k:k + 250], real=False)
        out.append(f'{name} {float(m.compute()):.4f} ({time.time() - t0:.0f}s)')
    print(path, '|', ' | '.join(out), flush=True)
