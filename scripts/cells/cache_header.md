### 2.6b GPU-Resident Training Tensor (added)

`TRAIN_TRANSFORM` is deterministic, so its output for all 202,599 images is computed once, stored as `uint8` (exactly `ToTensor() × 255`) and kept on the GPU. Training batches are then drawn by shuffled indices (same `drop_last` batching as `train_loader`), and the optional horizontal flip is applied on the GPU. The pixels are checked against `train_dataset`; `FID_REFERENCE_TRANSFORM` and the FINAL FID cell are unchanged.
