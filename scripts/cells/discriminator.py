# 40 points — DISCRIMINATOR IMPLEMENTATION
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # Section 2.2: the reverse of G. Blocks 1-4 (kernel 4, stride 2, padding 1) halve the
        # spatial size 64 -> 32 -> 16 -> 8 -> 4 with BatchNorm + LeakyReLU(0.2) (BatchNorm also
        # in the first block); block 5 (stride 1, padding 0) collapses 4x4 to one Sigmoid probability.
        self.block1 = conv2d(NUM_CHANNELS, DFC, 4, 2, 1, "LeakyReLU")   # (N, 64, 32, 32)
        self.block2 = conv2d(DFC, DFC * 2, 4, 2, 1, "LeakyReLU")        # (N, 128, 16, 16)
        self.block3 = conv2d(DFC * 2, DFC * 4, 4, 2, 1, "LeakyReLU")    # (N, 256, 8, 8)
        self.block4 = conv2d(DFC * 4, DFC * 8, 4, 2, 1, "LeakyReLU")    # (N, 512, 4, 4)
        self.block5 = conv2d(DFC * 8, 1, 4, 1, 0, "Sigmoid", batch_norm=False)  # (N, 1, 1, 1)

    def forward(self, image):
        x = self.block1(image)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.block5(x)                                           # P(real), (N, 1, 1, 1)
