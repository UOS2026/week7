"""How much does a 5k-vs-5k FID move with the choice of real images and latent noise?

Post-hoc analysis for the report (never used to choose settings). Uses only training images outside
the FINAL FID reference subset (FID_SEED 42): disjoint 5,000-image real subsets drawn from that pool,
(a) real vs real (the floor from finite samples) and (b) the final Generator vs real, each with its own
latent noise. Inception runs in float32 as in the validation FID (STEP 7b).
Usage (UBAI, in ~/ailab_w7, GPU node): python fid_noise.py final/DCGAN_final.pth
"""
import sys

import torch
import torch.nn as nn
from torchmetrics.image.fid import FrechetInceptionDistance

Z_SIZE, GFC, NUM_CHANNELS = 100, 64, 3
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


N, K = 5000, 5
data = torch.load('dataset/cache/celeba64_uint8.pt')
final_ref = torch.zeros(len(data), dtype=torch.bool)
final_ref[torch.randperm(len(data), generator=torch.Generator().manual_seed(42))[:N]] = True
pool = torch.nonzero(~final_ref).view(-1)
pool = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(0))]
subsets = [pool[k * N:(k + 1) * N] for k in range(2 * K)]

g = Generator().to(device)
g.load_state_dict(torch.load(sys.argv[1], map_location=device)['generator_state_dict'])
g.eval()


def fid(real_idx, fake_uint8):
    m = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    for k in range(0, N, 250):
        m.update(data[real_idx[k:k + 250]].to(device), real=True)
        m.update(fake_uint8[k:k + 250].to(device), real=False)
    return float(m.compute())


real_real = [fid(subsets[2 * k], data[subsets[2 * k + 1]]) for k in range(K)]
gen = []
for k in range(K):
    noise = torch.randn(N, Z_SIZE, 1, 1, generator=torch.Generator().manual_seed(1000 + k))
    with torch.no_grad():
        fake = torch.cat([((g(noise[i:i + 250].to(device)).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
                          for i in range(0, N, 250)])
    gen.append(fid(subsets[2 * k], fake))
t = torch.tensor
print('real vs real  :', [round(v, 2) for v in real_real], f'mean {t(real_real).mean():.2f} std {t(real_real).std():.2f}')
print('final G vs real:', [round(v, 2) for v in gen], f'mean {t(gen).mean():.2f} std {t(gen).std():.2f}')
