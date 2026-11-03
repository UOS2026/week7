# STEP 6b (added): LAYER-BY-LAYER CHECK AGAINST THE FIXED SPECIFICATION (Section 2.1 / 2.2)
SPEC_G = [  # (in, out, kernel, stride, padding, BatchNorm, activation, output shape without N)
    (100, 512, 4, 1, 0, True, nn.ReLU, (512, 4, 4)),
    (512, 256, 4, 2, 1, True, nn.ReLU, (256, 8, 8)),
    (256, 128, 4, 2, 1, True, nn.ReLU, (128, 16, 16)),
    (128, 64, 4, 2, 1, True, nn.ReLU, (64, 32, 32)),
    (64, 3, 4, 2, 1, False, nn.Tanh, (3, 64, 64)),
]
SPEC_D = [
    (3, 64, 4, 2, 1, True, nn.LeakyReLU, (64, 32, 32)),
    (64, 128, 4, 2, 1, True, nn.LeakyReLU, (128, 16, 16)),
    (128, 256, 4, 2, 1, True, nn.LeakyReLU, (256, 8, 8)),
    (256, 512, 4, 2, 1, True, nn.LeakyReLU, (512, 4, 4)),
    (512, 1, 4, 1, 0, False, nn.Sigmoid, (1, 1, 1)),
]


def check_blocks(model, spec, conv_type, x, name):
    blocks = [m for m in model.children()]
    assert len(blocks) == 5, f"{name}: expected 5 blocks, found {len(blocks)}"
    print(f"{name}: input {tuple(x.shape[1:])}")
    for i, (block, (c_in, c_out, k, s, p, bn, act, shape)) in enumerate(zip(blocks, spec), 1):
        conv = block[0]
        assert type(conv) is conv_type and conv.bias is None
        assert (conv.in_channels, conv.out_channels) == (c_in, c_out)
        assert (conv.kernel_size, conv.stride, conv.padding) == ((k, k), (s, s), (p, p))
        assert any(isinstance(m, nn.BatchNorm2d) for m in block) == bn
        assert isinstance(block[-1], act)
        if act is nn.LeakyReLU:
            assert block[-1].negative_slope == 0.2
        x = block(x)
        assert tuple(x.shape[1:]) == shape
        print(f"  {name}{i}: {conv_type.__name__}({c_in}->{c_out}, k{k} s{s} p{p})"
              f"{' + BatchNorm' if bn else ''} + {act.__name__:9s} -> {tuple(x.shape[1:])}")
    return x


with torch.no_grad():
    model_G.eval(); model_D.eval()
    fake = check_blocks(model_G, SPEC_G, nn.ConvTranspose2d, torch.randn(2, Z_SIZE, 1, 1, device=device), "G")
    prob = check_blocks(model_D, SPEC_D, nn.Conv2d, fake, "D")
    model_G.train(); model_D.train()
assert fake.min() >= -1 and fake.max() <= 1 and prob.min() >= 0 and prob.max() <= 1
count = lambda m: sum(p.numel() for p in m.parameters())
print(f"Parameters: G {count(model_G):,} | D {count(model_D):,}")
print("Layer-by-layer specification check: PASSED")
