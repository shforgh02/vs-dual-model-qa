# Stage 03 — comparison models (zero-shot on the external cohort)

All comparison outputs are scored with the same code and reference as Model A
(`evaluate_baseline_masks.py` for binary masks; Model B probabilities go through the full
pipeline in `07_external_eval` because they are post-processed exactly like Model A).

## Model B: Kujawa et al. 2024 — nnU-Net (MC-RC + SC-GK)
Public weights: https://zenodo.org/records/10363647 (`Dataset920_VSMCRCSCGKT1`, `Dataset921_VSMCRCSCGKT2`).
Not redistributed here. Inference (5 folds, default test-time augmentation, probabilities saved):

```bash
export nnUNet_results=<folder containing Dataset920_* and Dataset921_*>
nnUNetv2_predict -i <external>/ceT1/imagesTs -o <pred>/kujawa_ceT1 -d 920 -c 3d_fullres -f 0 1 2 3 4 --save_probabilities
nnUNetv2_predict -i <external>/hrT2/imagesTs -o <pred>/kujawa_hrT2 -d 921 -c 3d_fullres -f 0 1 2 3 4 --save_probabilities
```
Originally run on Modal (8 parallel A10G workers, `-num_parts 8`).

## BiomedParse v2 (Microsoft) — vision-language foundation model
`biomedparse_v2_infer.py` — run inside a clone of https://github.com/microsoft/BiomedParse (v2),
weights `microsoft/BiomedParse/biomedparse_v2.ckpt` from Hugging Face. Text prompt
"vestibular schwannoma"; intensities clipped to the 0.5–99.5th percentile and scaled to 0–255;
3D inference on stacked 512 × 512 slices; output thresholded at 0.5. Volumes that raise an error
are written as empty masks and listed in `inference_failures.txt`.

```bash
python biomedparse_v2_infer.py --arma-images <ceT1 imagesTs> --armb-images <hrT2 imagesTs> --out-dir <pred>/biomedparse
python evaluate_baseline_masks.py --model BiomedParse --arm A --masks-dir <pred>/biomedparse/ArmA_ceT1 --run-dir <work>/final --out BiomedParse_ArmA.csv
python evaluate_baseline_masks.py --model BiomedParse --arm B --masks-dir <pred>/biomedparse/ArmB_T2  --run-dir <work>/final --out BiomedParse_ArmB.csv
```

## Shapey et al. 2021 — 2.5D U-Net with attention (TCIA VS-SEG)
Official code and weights: https://github.com/KCL-BMEIS/VS_Seg (`UNet2d5_Att_Hard_T1_final`,
`UNet2d5_Att_Hard_T2_final`), environment `shapey_env`. The repository reads its test list in
`params/VSparams.py::load_T1_or_T2_data`; point `img_dir` / `lbl_dir` at the external
`imagesTs` / `labelsTs` and run

```bash
python VS_inference.py --results_folder_name <.../UNet2d5_Att_Hard_T1_final> --dataset T1
python VS_inference.py --results_folder_name <.../UNet2d5_Att_Hard_T2_final> --dataset T2
```
then score the NIfTI outputs with `evaluate_baseline_masks.py --model Shapey`. Only ceT1 was evaluated.
