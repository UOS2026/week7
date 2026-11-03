# 40 points — GENERATOR IMPLEMENTATION
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        # Section 2.1: five transposed convolutions, kernel 4.
        # Block 1 (stride 1, padding 0) turns the 1x1 latent "image" into a 4x4 map;
        # blocks 2-5 (stride 2, padding 1) each double the spatial size: 4 -> 8 -> 16 -> 32 -> 64.
        self.block1 = upconv2d(Z_SIZE, GFC * 8, 4, 1, 0, "ReLU")       # (N, 512, 4, 4)
        self.block2 = upconv2d(GFC * 8, GFC * 4, 4, 2, 1, "ReLU")      # (N, 256, 8, 8)
        self.block3 = upconv2d(GFC * 4, GFC * 2, 4, 2, 1, "ReLU")      # (N, 128, 16, 16)
        self.block4 = upconv2d(GFC * 2, GFC, 4, 2, 1, "ReLU")          # (N, 64, 32, 32)
        # Last block: no BatchNorm, Tanh maps the output to [-1, 1] like the normalized data.
        self.block5 = upconv2d(GFC, NUM_CHANNELS, 4, 2, 1, "Tanh", batch_norm=False)  # (N, 3, 64, 64)

    def forward(self, z):
        # The latent vector is used as a (N, 100, 1, 1) tensor; (N, 100) input is reshaped.
        x = z.view(z.size(0), Z_SIZE, 1, 1)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.block5(x)
