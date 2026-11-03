# STEP 1: IMPORT LIBRARIES AND CONFIGURE TRAINING
# FIXED ARCHITECTURE CONSTANTS — DO NOT CHANGE.
import os
import random
import zipfile
import urllib.request
from pathlib import Path
import copy

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import datasets as dset, transforms
import matplotlib.pyplot as plt

%matplotlib inline

IMG_SIZE = 64
Z_SIZE = 100
GFC = 64
DFC = 64
NUM_CHANNELS = 3

# EDITABLE TRAINING SETTINGS — NO MAXIMUM EPOCH COUNT.
BATCH_SIZE = 128
NUM_EPOCHS = 200                # baseline: 5
LEARNING_RATE = 0.0002          # Generator learning rate
BETA1 = 0.5
TRAIN_SEED = 42

# Additional training knobs. Values = final configuration chosen by validation FID (Section 4.1b);
# "baseline:" comments give the setting that reproduces the instructor's baseline.
LR_D = None                     # Discriminator learning rate; None = LEARNING_RATE (TTUR when different)
BETA2 = 0.999
LR_SCHEDULE = "constant"        # "constant" | "linear" (to 0 over the last LR_DECAY_EPOCHS) | "cosine"
LR_DECAY_EPOCHS = 0
WEIGHT_INIT = "dcgan"           # baseline: "xavier". "xavier" (provided helpers) | "dcgan" (N(0, 0.02); BN gamma N(1, 0.02))
LOSS = "bce"                    # "bce" (baseline) | "lsgan" (least squares on the Sigmoid output)
REAL_LABEL = 1.0                # Discriminator target for real images (< 1: one-sided label smoothing)
D_STEPS = 1                     # Discriminator updates per Generator update
G_STEPS = 2                     # baseline: 1. Generator updates per Discriminator update (fresh noise each)
AUG_HFLIP = True                # baseline: False. random horizontal flip of the training faces
DIFF_AUG = ""                   # DiffAugment on every Discriminator input (real and fake, D and G updates):
                                # "" (off) or a comma list of "color", "translation", "cutout"
R1_GAMMA = 0.03                 # baseline: 0.0. R1 gradient penalty on real images (Discriminator logit); 0 = off
R1_EVERY = 4                    # lazy R1: applied every N Discriminator steps with weight x N
EMA_DECAY = 0.9999              # baseline: 0.0. exponential moving average of the Generator weights (0 = off)
SUBMIT_EMA = True               # if EMA is on, the final model_G uses the EMA weights
BN_RECALIBRATE = True           # re-estimate G's BatchNorm running statistics before eval-mode sampling
FID_EVERY = 1                   # validation FID (Section 4.1b) every N epochs; 0 = off
SELECT = "best"                 # baseline: "last". "last" | "best" (epoch with the lowest validation FID)
STEPS_PER_EPOCH_LIMIT = None    # smoke tests only; None = full epochs
# --- sweep overrides ---

assert isinstance(NUM_EPOCHS, int) and NUM_EPOCHS >= 1
assert isinstance(BATCH_SIZE, int) and BATCH_SIZE >= 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(TRAIN_SEED)
np.random.seed(TRAIN_SEED)
torch.manual_seed(TRAIN_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(TRAIN_SEED)
    torch.backends.cudnn.benchmark = True

print("Device:", device)
print("Epochs:", NUM_EPOCHS, "| Batch size:", BATCH_SIZE)
print(f"LR G/D: {LEARNING_RATE}/{LEARNING_RATE if LR_D is None else LR_D} | betas: ({BETA1}, {BETA2}) | "
      f"schedule: {LR_SCHEDULE}({LR_DECAY_EPOCHS}) | init: {WEIGHT_INIT} | loss: {LOSS} | real label: {REAL_LABEL}")
print(f"D/G steps: {D_STEPS}/{G_STEPS} | hflip: {AUG_HFLIP} | DiffAugment: {DIFF_AUG or 'off'} | "
      f"R1: {R1_GAMMA} (every {R1_EVERY}) | EMA: {EMA_DECAY} | BN recal: {BN_RECALIBRATE} | select: {SELECT}")
