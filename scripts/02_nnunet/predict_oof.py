"""Out-of-fold inference: predict each development fold with the model trained without it.

Saves softmax probabilities (.npz) needed by the blob gate, meta-learner features and the
internal cross-validation. Settings: tile step 0.5, Gaussian weighting, mirroring TTA,
checkpoint_best.pth (as used for the released OOF predictions).

Usage: python predict_oof.py --fold 0 --splits splits_final.json --images-tr <imagesTr> \
          --model-folder <nnUNet_results/Dataset301_ArmA_ceT1/nnUNetTrainer__nnUNetPlans__3d_fullres> \
          --out-dir <val_fold_0/output>
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path


def main(argv=None):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--images-tr", required=True)
    ap.add_argument("--model-folder", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--checkpoint", default="checkpoint_best.pth")
    args = ap.parse_args(argv)

    cases = json.load(open(args.splits))[args.fold]["val"]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inputs, outputs = [], []
    for c in cases:
        p = Path(args.images_tr) / f"{c}_0000.nii.gz"
        if p.exists():
            inputs.append([str(p)])
            outputs.append(str(out / c))
    print(f"fold {args.fold}: {len(inputs)} / {len(cases)} images found")
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                           perform_everything_on_device=True,
                           device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                           verbose=False, verbose_preprocessing=False, allow_tqdm=True)
    pred.initialize_from_trained_model_folder(args.model_folder, use_folds=(args.fold,),
                                              checkpoint_name=args.checkpoint)
    pred.predict_from_files(inputs, outputs, save_probabilities=True, overwrite=False,
                            num_processes_preprocessing=1, num_processes_segmentation_export=1)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
