# Stage 02 — nnU-Net v2 training and inference

Two independent single-channel models, same recipe:

| | Dataset301_ArmA_ceT1 | Dataset302_ArmB_T2 |
|---|---|---|
| Input | contrast-enhanced T1 | high-resolution T2 |
| Training scans | 712 (TCIA VS-SEG 242 + UCSD 470) | 712 (same scans, T2 channel) |
| Configuration | 3d_fullres, default planner | 3d_fullres, default planner |
| Patch size (z, y, x) | 24 × 256 × 256 | 20 × 256 × 320 |
| Target spacing | 1.5 × 0.352 × 0.352 mm | 1.5 × 0.352 × 0.352 mm |
| Batch size | 2 | 2 |

Trainer `nnUNetTrainer` (defaults): 1,000 epochs × 250 iterations, SGD with Nesterov momentum 0.99,
initial LR 0.01 with polynomial decay, weight decay 3e-5, Dice + cross-entropy with deep
supervision, foreground oversampling 0.33. Software on the training instance: nnU-Net v2,
PyTorch 2.4.1 + CUDA 12.4, cuDNN 9.1 (from `debug.json`).

Folds: `config/splits_final.json` (patient-clustered, identical for both datasets; see
`make_splits.py`). 712 scans / 422 patients; UCSD longitudinal scans of one patient never span
training and validation.

## Commands (as run on the cloud instance)

```bash
export nnUNet_raw=/workspace/nnUNet_raw
export nnUNet_preprocessed=/workspace/nnUNet_preprocessed
export nnUNet_results=/workspace/nnUNet_results

nnUNetv2_plan_and_preprocess -d 301 -c 3d_fullres
nnUNetv2_plan_and_preprocess -d 302 -c 3d_fullres
cp config/splits_final.json $nnUNet_preprocessed/Dataset301_ArmA_ceT1/
cp config/splits_final.json $nnUNet_preprocessed/Dataset302_ArmB_T2/

for f in 0 1 2 3 4; do
  nnUNetv2_train 301 3d_fullres $f
  nnUNetv2_train 302 3d_fullres $f
done
```

External cohort (5-fold ensemble, probabilities saved):

```bash
nnUNetv2_predict -i <external>/ceT1/imagesTs -o <pred>/ours_ceT1 -d 301 -c 3d_fullres \
    -f 0 1 2 3 4 --save_probabilities -chk checkpoint_best.pth
nnUNetv2_predict -i <external>/hrT2/imagesTs -o <pred>/ours_hrT2 -d 302 -c 3d_fullres \
    -f 0 1 2 3 4 --save_probabilities -chk checkpoint_best.pth
```

Out-of-fold probabilities for the development data (needed by stages 05, 06, 08):

```bash
for f in 0 1 2 3 4; do python predict_oof.py --fold $f --splits config/splits_final.json \
    --images-tr $nnUNet_raw/Dataset301_ArmA_ceT1/imagesTr \
    --model-folder $nnUNet_results/Dataset301_ArmA_ceT1/nnUNetTrainer__nnUNetPlans__3d_fullres \
    --out-dir oof/val_fold_$f/output; done
```

> **Checkpoint.** All inference (external ensemble and out-of-fold) used `checkpoint_best.pth`
> (`-chk checkpoint_best.pth`): the epoch with the highest exponential-moving-average validation
> pseudo-Dice — ceT1 folds 0–4: epochs 998, 893, 960, 974, 990; hrT2: 991, 944, 968, 988, 986.

Files in `config/`: `dataset.json`, `plans.json`, `dataset_fingerprint.json` for both datasets,
and the fold split. Trained weights: see `../../weights/README.md`.
