# STEP 3b (added): KEEP THE TRAINING IMAGES ON THE GPU
# TRAIN_TRANSFORM above is deterministic (Resize -> CenterCrop -> ToTensor -> Normalize), so its
# output is stored once as uint8 (ToTensor x 255, exact) and kept on the GPU. Every epoch then
# shuffles an index tensor instead of decoding 202,599 JPEG files again. Random augmentation
# (AUG_HFLIP) is applied per batch on the GPU. The FID reference images are not affected.
CACHE_PATH = Path("./dataset/cache/celeba64_uint8.pt")
if CACHE_PATH.exists():
    train_uint8 = torch.load(CACHE_PATH)
else:
    print("Building the uint8 cache of TRAIN_TRANSFORM outputs ...")
    cache_dataset = dset.ImageFolder(root=str(DATA_ROOT), transform=transforms.Compose(
        TRAIN_TRANSFORM.transforms[:2] + [transforms.PILToTensor()]))   # Resize, CenterCrop
    cache_loader = torch.utils.data.DataLoader(
        cache_dataset, batch_size=1024, shuffle=False, num_workers=min(8, os.cpu_count()))
    train_uint8 = torch.cat([images for images, _ in cache_loader])
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = CACHE_PATH.with_suffix(f".tmp{os.getpid()}")
    torch.save(train_uint8, tmp_path)
    os.replace(tmp_path, CACHE_PATH)

assert train_uint8.dtype == torch.uint8
assert train_uint8.shape == (len(train_dataset), NUM_CHANNELS, IMG_SIZE, IMG_SIZE)
for k in (0, len(train_dataset) // 2, len(train_dataset) - 1):   # same pixels as TRAIN_TRANSFORM
    assert torch.allclose(train_uint8[k].float() / 127.5 - 1.0, train_dataset[k][0], atol=1e-6)
train_uint8 = train_uint8.to(device)
print("Training tensor:", tuple(train_uint8.shape), train_uint8.dtype, "on", train_uint8.device)
