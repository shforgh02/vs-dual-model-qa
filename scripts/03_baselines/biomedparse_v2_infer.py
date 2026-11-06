"""BiomedParse v2 (Microsoft) zero-shot 3D inference, text prompt "vestibular schwannoma".

The first part re-implements small detectron2/fvcore helpers so the model loads without them.
"""
import os
import sys
import types
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Callable
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import nibabel as nib
from tqdm import tqdm
from huggingface_hub import hf_hub_download
import hydra
from hydra import compose
from hydra.core.global_hydra import GlobalHydra

# ================= 0. COMPLETE DETECTRON2 WINDOWS SHIM =================
def c2_xavier_fill(module: nn.Module) -> None:
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.kaiming_uniform_(module.weight, a=1)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, 0)

def c2_msra_fill(module: nn.Module) -> None:
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, 0)

@dataclass
class ShapeSpec:
    channels: Optional[int] = None
    height: Optional[int] = None
    width: Optional[int] = None
    stride: Optional[int] = None

class FrozenBatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features) - eps)

    def forward(self, x):
        if x.requires_grad:
            scale = self.weight * (self.running_var + self.eps).rsqrt()
            bias = self.bias - self.running_mean * scale
            scale = scale.reshape(1, -1, 1, 1)
            bias = bias.reshape(1, -1, 1, 1)
            return x * scale + bias
        else:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)

def get_norm(norm, out_channels):
    if norm is None or norm == "":
        return None
    if isinstance(norm, str):
        if norm in ["BN", "SyncBN", "BatchNorm2d"]:
            return nn.BatchNorm2d(out_channels)
        elif norm in ["FrozenBN", "FrozenBatchNorm2d"]:
            return FrozenBatchNorm2d(out_channels)
        elif norm == "GN":
            return nn.GroupNorm(32, out_channels)
        elif norm in ["LN", "LayerNorm"]:
            return nn.GroupNorm(1, out_channels)
        return None
    elif callable(norm):
        return norm(out_channels)
    return norm

class Conv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode="zeros", device=None, dtype=None, norm=None, activation=None):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias, padding_mode=padding_mode, device=device, dtype=dtype)
        self.norm = norm
        self.activation = activation

    def forward(self, x):
        x = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x

class ConvTranspose2d(nn.ConvTranspose2d):
    def __init__(self, *args, **kwargs):
        norm = kwargs.pop("norm", None)
        activation = kwargs.pop("activation", None)
        super().__init__(*args, **kwargs)
        self.norm = norm
        self.activation = activation

    def forward(self, x):
        x = F.conv_transpose2d(x, self.weight, self.bias, self.stride, self.padding, self.output_padding, self.groups, self.dilation)
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x

class CNNBlockBase(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

try:
    from torchvision.ops import DeformConv2d as DeformConv
except Exception:
    class DeformConv(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        def forward(self, x, offset, mask=None):
            return self.conv(x)

class Registry:
    def __init__(self, name):
        self._name = name
        self._obj_map = {}
    def register(self, target=None):
        if target is None:
            def _register(obj):
                self._obj_map[obj.__name__] = obj
                return obj
            return _register
        if callable(target):
            self._obj_map[target.__name__] = target
            return target
        def _register(obj):
            self._obj_map[target] = obj
            return obj
        return _register
    def get(self, name):
        return self._obj_map.get(name)

def configurable(init_func=None, *, from_config=None):
    if init_func is not None:
        return init_func
    def wrapper(func):
        return func
    return wrapper

class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, *args, **kwargs):
        raise NotImplementedError
    @property
    def size_divisibility(self) -> int:
        return 0
    def output_shape(self):
        return {}

def _create_module(name):
    mod = types.ModuleType(name)
    mod.__file__ = os.path.join(*name.split(".")) + ".py"
    mod.__path__ = []
    return mod

d2 = _create_module("detectron2")
d2_layers = _create_module("detectron2.layers")
d2_modeling = _create_module("detectron2.modeling")
d2_config = _create_module("detectron2.config")
d2_utils = _create_module("detectron2.utils")
d2_utils_registry = _create_module("detectron2.utils.registry")
d2_structures = _create_module("detectron2.structures")

fvcore = _create_module("fvcore")
fvcore_nn = _create_module("fvcore.nn")
fvcore_weight_init = _create_module("fvcore.nn.weight_init")

d2_layers.Conv2d = Conv2d
d2_layers.ConvTranspose2d = ConvTranspose2d
d2_layers.BatchNorm2d = nn.BatchNorm2d
d2_layers.FrozenBatchNorm2d = FrozenBatchNorm2d
d2_layers.ShapeSpec = ShapeSpec
d2_layers.get_norm = get_norm
d2_layers.DeformConv = DeformConv
d2_layers.ModulatedDeformConv = DeformConv
d2_layers.cat = torch.cat
d2_layers.interpolate = F.interpolate
d2_layers.CNNBlockBase = CNNBlockBase
d2_layers.c2_msra_fill = c2_msra_fill
d2_layers.c2_xavier_fill = c2_xavier_fill

d2_modeling.Backbone = Backbone
d2_modeling.ShapeSpec = ShapeSpec
d2_modeling.SEM_SEG_HEADS_REGISTRY = Registry("SEM_SEG_HEADS")
d2_modeling.META_ARCH_REGISTRY = Registry("META_ARCH")
d2_modeling.BACKBONE_REGISTRY = Registry("BACKBONE")
d2_modeling.ROI_HEADS_REGISTRY = Registry("ROI_HEADS")
d2_modeling.PROPOSAL_GENERATOR_REGISTRY = Registry("PROPOSAL_GENERATOR")
d2_modeling.TRANSFORMER_DECODER_REGISTRY = Registry("TRANSFORMER_DECODER")

d2_config.configurable = configurable
d2_utils_registry.Registry = Registry
fvcore_weight_init.c2_msra_fill = c2_msra_fill
fvcore_weight_init.c2_xavier_fill = c2_xavier_fill

d2.layers = d2_layers
d2.modeling = d2_modeling
d2.config = d2_config
d2.utils = d2_utils
d2.utils.registry = d2_utils_registry
d2.structures = d2_structures
fvcore.nn = fvcore_nn
fvcore.nn.weight_init = fvcore_weight_init

sys.modules["detectron2"] = d2
sys.modules["detectron2.layers"] = d2_layers
sys.modules["detectron2.modeling"] = d2_modeling
sys.modules["detectron2.modeling.backbone"] = d2_modeling
sys.modules["detectron2.config"] = d2_config
sys.modules["detectron2.structures"] = d2_structures
sys.modules["detectron2.utils"] = d2_utils
sys.modules["detectron2.utils.registry"] = d2_utils_registry
sys.modules["fvcore"] = fvcore
sys.modules["fvcore.nn"] = fvcore_nn
sys.modules["fvcore.nn.weight_init"] = fvcore_weight_init
# ==============================================================================

from utils import process_input, process_output, slice_nms
from inference import postprocess

# ================= CONFIGURATION =================
# Run from inside a clone of https://github.com/microsoft/BiomedParse (v2 branch), environment
# `biomedparse_env`. Paths come from the command line (originally hard-coded).
import argparse
_ap = argparse.ArgumentParser(description="Zero-shot BiomedParse v2 inference on the external cohort")
_ap.add_argument("--arma-images", required=True, help="ceT1 imagesTs folder")
_ap.add_argument("--armb-images", required=True, help="hrT2 imagesTs folder")
_ap.add_argument("--out-dir", required=True)
_args = _ap.parse_args()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROMPT = "vestibular schwannoma"
OUTPUT_BASE = _args.out_dir
DATASETS_TO_TEST = {"ArmA_ceT1": _args.arma_images, "ArmB_T2": _args.armb_images}
FAILED = []  # cases where inference raised an error (an empty mask is written for them)

# ================= 1. LOAD BIOMEDPARSE V2 =================
print(f"[1/3] Loading Microsoft BiomedParse 3D on {DEVICE}...")

config_dir = os.path.abspath("configs/model")
GlobalHydra.instance().clear()
hydra.initialize_config_dir(config_dir=config_dir, job_name="vs_inference", version_base="1.3")
cfg = compose(config_name="biomedparse_3D")
model = hydra.utils.instantiate(cfg, _convert_="object")

# Download official v2 weights
weights_path = hf_hub_download(
    repo_id="microsoft/BiomedParse",
    filename="biomedparse_v2.ckpt"
)
model.load_pretrained(weights_path)
model = model.to(DEVICE).eval()
print("[2/3] Model weights loaded successfully!\n")

# ================= 2. RUN INFERENCE =================
print("[3/3] Starting Batch Inference...")

for arm_name, input_dir in DATASETS_TO_TEST.items():
    arm_output_dir = os.path.join(OUTPUT_BASE, arm_name)
    os.makedirs(arm_output_dir, exist_ok=True)
    
    image_files = sorted(glob.glob(os.path.join(input_dir, "*.nii*")))
    print(f"\n[{arm_name}] Found {len(image_files)} test volumes in {input_dir}")
    print(f"Destination: {arm_output_dir}")

    for file_path in tqdm(image_files, desc=f"Segmenting {arm_name}"):
        filename = os.path.basename(file_path)
        out_filename = filename.replace("_0000.nii.gz", ".nii.gz")
        save_path = os.path.join(arm_output_dir, out_filename)

        # 1. Load NIfTI Image
        nii = nib.load(file_path)
        img_data = nii.get_fdata().astype(np.float32)
        affine = nii.affine
        header = nii.header

        # 2. Recommended MRI normalization (0.5th to 99.5th percentile to [0, 255])
        p_low, p_high = np.percentile(img_data, 0.5), np.percentile(img_data, 99.5)
        if p_high > p_low:
            img_norm = np.clip((img_data - p_low) / (p_high - p_low) * 255.0, 0, 255).astype(np.uint8)
        else:
            img_norm = np.clip(img_data, 0, 255).astype(np.uint8)

        # 3. Model Preprocessing & 3D Forward Pass
        try:
            imgs_proc, pad_width, padded_size, valid_axis = process_input(img_norm, 512)
            imgs_tensor = imgs_proc.to(DEVICE).int()

            input_dict = {
                "image": imgs_tensor.unsqueeze(0),
                "text": [PROMPT]
            }

            with torch.no_grad():
                output = model(input_dict, mode="eval", slice_batch_size=4)
                
                if "predictions" in output and "pred_gmasks" in output["predictions"]:
                    mask_preds = output["predictions"]["pred_gmasks"]
                    mask_preds = F.interpolate(
                        mask_preds, size=(512, 512), mode="bicubic", align_corners=False, antialias=True
                    )
                    mask_preds = postprocess(mask_preds, output["predictions"]["object_existence"])
                    
                    if isinstance(mask_preds, torch.Tensor) and mask_preds.dim() == 4 and mask_preds.shape[0] == 1:
                        mask_preds = mask_preds.squeeze(0)
                        
                    pred_vol = process_output(mask_preds, pad_width, padded_size, valid_axis)
                    pred_bin = (pred_vol > 0.5).astype(np.uint8)
                else:
                    pred_bin = np.zeros(img_data.shape, dtype=np.uint8)

        except Exception as e:
            print(f"\n[Warning] Error on {filename}: {e}")
            FAILED.append(f"{arm_name}/{filename}: {e}")
            pred_bin = np.zeros(img_data.shape, dtype=np.uint8)

        # 4. Save NIfTI mask (.nii.gz)
        out_nii = nib.Nifti1Image(pred_bin, affine=affine, header=header)
        nib.save(out_nii, save_path)

print(f"\nFinished all test volumes! Predictions are stored in:\n{OUTPUT_BASE}")
with open(os.path.join(OUTPUT_BASE, "inference_failures.txt"), "w") as fh:
    fh.write("\n".join(FAILED))
print(f"{len(FAILED)} volumes failed and were written as empty masks (see inference_failures.txt)")