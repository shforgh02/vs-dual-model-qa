# Trained weights

The weights are not stored in this repository. The weights of Model A and of the component-selection network are
available from the corresponding author on reasonable request.

| Model | Files |
|---|---|
| nnU-Net v2, ceT1 (Dataset301_ArmA_ceT1, 3d_fullres, 5 folds) | `fold_k/checkpoint_best.pth`, `plans.json`, `dataset.json`, `dataset_fingerprint.json` |
| nnU-Net v2, hrT2 (Dataset302_ArmB_T2, 3d_fullres, 5 folds) | same |
| Component-selection network (`AnatomicalBlobGate`, 5 folds) | `blob_gate_fold_{0..4}.pth` |
| QA meta-learner (XGBoost, 5 folds) | refit by `scripts/08_triage/meta_learner.py` |

Third-party models:
- Model B (Kujawa et al.): https://doi.org/10.5281/zenodo.10363647
- BiomedParse v2: Hugging Face `microsoft/BiomedParse`
- Shapey et al.: https://github.com/KCL-BMEIS/VS_Seg

Place the files so that `models.blob_gate_dir` in `config/paths.yaml` points at the component-selection folder and
`nnUNet_results` contains the two dataset folders.
