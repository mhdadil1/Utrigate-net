"""
BraTS 2019 / 2020 data pipeline, training and full-volume evaluation for UTriGate-Net
(TensorFlow 2.16+ / Keras 3).

Follows Sections 4.1-4.2 of Zhou et al., Expert Systems With Applications 321 (2026) 132258,
with changes needed to run on small GPUs (e.g. RTX 3050 4 GB). Every deviation from the
paper is switchable and is listed under --help / in the printed run configuration.

Paper settings kept by default
    Adam, lr 5e-4, batch size 1, LR x0.5 every 10 epochs, early stopping (patience 50),
    8:2 train/validation split, WT / TC / ET targets, URWL (lambda = 0.1).

Resource-related options (NOT in the paper)
    --low_vram          preset: 64^3 patches, filters (4,8,16,32,64,128), mixed precision
    --patch_size        default 128 128 128 (paper); 64 64 64 for 4 GB GPUs
    --filters           default 8 16 32 64 128 256 (paper)
    --mixed_precision   float16 compute, float32 InstanceNorm statistics and outputs
    --cache_dir         one-off conversion of NIfTI -> brain-cropped float16 .npy (+ fast mmap reads)
    --samples_per_case  several random patches per case per epoch
    --min_lr            floor for the step schedule (paper schedule reaches ~5e-7 by epoch 100)

Evaluation
    Full volume sliding-window inference (not a single centre crop), BraTS empty-mask
    conventions (Dice = 1 if both empty; HD95 = 0 if both empty, 373.13 mm if only one is).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from utrigate_net import (
    URWLoss,
    build_utrigate_net,
    compute_hausdorff_distance_3d,
    dsc_avg,
    dsc_et,
    dsc_tc,
    dsc_wt,
)

MODALITIES = ("flair", "t2", "t1ce", "t1")  # channel order of the network input
REGION_NAMES = ("WT", "TC", "ET")


# ==============================================================================
# 1. Preprocessing helpers
# ==============================================================================

def normalize_mri_volume(volume: np.ndarray) -> np.ndarray:
    """Z-score normalisation over non-zero (brain) voxels; background stays 0."""
    volume = volume.astype(np.float32)
    brain_mask = volume > 0
    if np.any(brain_mask):
        mean = float(np.mean(volume[brain_mask]))
        std = float(np.std(volume[brain_mask]))
        volume[brain_mask] = (volume[brain_mask] - mean) / (std + 1e-8)
    return volume


def convert_brats_labels_to_subregions(seg_volume: np.ndarray) -> np.ndarray:
    """Raw BraTS labels {0,1,2,4} -> 3 overlapping binary channels [WT, TC, ET]."""
    seg = np.rint(seg_volume).astype(np.int32)
    wt = np.isin(seg, [1, 2, 4]).astype(np.float32)
    tc = np.isin(seg, [1, 4]).astype(np.float32)
    et = (seg == 4).astype(np.float32)
    return np.stack([wt, tc, et], axis=-1)


def brain_bounding_box(image_4d: np.ndarray, margin: int = 2) -> Tuple[slice, slice, slice]:
    """Bounding box of non-zero voxels over all modalities."""
    nz = np.any(image_4d != 0, axis=-1)
    if not nz.any():
        return slice(0, image_4d.shape[0]), slice(0, image_4d.shape[1]), slice(0, image_4d.shape[2])
    coords = np.argwhere(nz)
    lo = np.maximum(coords.min(axis=0) - margin, 0)
    hi = np.minimum(coords.max(axis=0) + 1 + margin, nz.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))  # type: ignore[return-value]


def pad_to_min_size(arr: np.ndarray, min_size: Tuple[int, int, int]) -> np.ndarray:
    pads = [(0, max(0, m - s)) for s, m in zip(arr.shape[:3], min_size)]
    pads += [(0, 0)] * (arr.ndim - 3)
    if any(p[1] > 0 for p in pads):
        arr = np.pad(arr, pads, mode="constant")
    return arr


# ==============================================================================
# 2. Dataset discovery + one-off cache
# ==============================================================================

def discover_brats_cases(data_dir: str) -> List[Dict[str, str]]:
    """Recursively finds BraTS 2019 (HGG/LGG) or 2020 case folders."""
    cases: List[Dict[str, str]] = []
    if not data_dir or not os.path.isdir(data_dir):
        return cases

    for root, dirs, files in os.walk(data_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "checkpoints_utrigate_net"]
        nii_files = [f for f in files if f.endswith(".nii") or f.endswith(".nii.gz")]
        if len(nii_files) < 5:
            continue

        modality_map: Dict[str, str] = {}
        for fname in nii_files:
            lower = fname.lower()
            full_path = os.path.join(root, fname)
            if "_flair." in lower:
                modality_map["flair"] = full_path
            elif "_t2." in lower:
                modality_map["t2"] = full_path
            elif "_t1ce." in lower:
                modality_map["t1ce"] = full_path
            elif "_t1." in lower:
                modality_map["t1"] = full_path
            elif "_seg." in lower:
                modality_map["seg"] = full_path

        if all(k in modality_map for k in (*MODALITIES, "seg")):
            modality_map["case_id"] = os.path.basename(root)
            cases.append(modality_map)

    cases.sort(key=lambda x: x["case_id"])
    return cases


def _cache_paths(cache_dir: str, case_id: str) -> Dict[str, str]:
    return {
        "img": os.path.join(cache_dir, f"{case_id}_img.npy"),   # (D,H,W,4) float16, brain-cropped
        "seg": os.path.join(cache_dir, f"{case_id}_seg.npy"),   # (D,H,W)   uint8 raw labels {0,1,2,4}
        "fg": os.path.join(cache_dir, f"{case_id}_fg.npy"),     # (N,3)     int16 tumour voxel coords
    }


def build_cache(cases: List[Dict[str, str]], cache_dir: str, max_fg_points: int = 4000) -> None:
    """Converts each case once: z-score, crop to brain box, store float16 + raw labels."""
    import nibabel as nib

    os.makedirs(cache_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    for i, case in enumerate(cases):
        paths = _cache_paths(cache_dir, case["case_id"])
        if all(os.path.exists(p) for p in paths.values()):
            continue
        print(f"[cache] {i + 1}/{len(cases)} {case['case_id']}", flush=True)
        vols = [normalize_mri_volume(nib.load(case[m]).get_fdata(dtype=np.float32)) for m in MODALITIES]
        image = np.stack(vols, axis=-1)
        seg = np.rint(nib.load(case["seg"]).get_fdata(dtype=np.float32)).astype(np.uint8)
        box = brain_bounding_box(image)
        image, seg = image[box], seg[box]
        fg = np.argwhere(seg > 0)
        if len(fg) > max_fg_points:
            fg = fg[rng.choice(len(fg), max_fg_points, replace=False)]
        np.save(paths["img"], image.astype(np.float16))
        np.save(paths["seg"], seg)
        np.save(paths["fg"], fg.astype(np.int16))


def load_cached_case(cache_dir: str, case_id: str, mmap: bool = True):
    paths = _cache_paths(cache_dir, case_id)
    mode = "r" if mmap else None
    return (
        np.load(paths["img"], mmap_mode=mode),
        np.load(paths["seg"], mmap_mode=mode),
        np.load(paths["fg"]),
    )


def labels_to_subregions_uint8(seg: np.ndarray) -> np.ndarray:
    return convert_brats_labels_to_subregions(seg)


# ==============================================================================
# 3. Patch sampling + Keras Sequence
# ==============================================================================

def sample_patch_origin(
    shape: Tuple[int, int, int],
    patch: Tuple[int, int, int],
    fg_coords: np.ndarray,
    is_training: bool,
    foreground_prob: float,
) -> Tuple[int, int, int]:
    """Training: tumour-centred with prob. `foreground_prob`, else uniform.
    Validation: deterministic, centred on the tumour centroid (or the volume centre)."""
    origin = []
    if is_training:
        if len(fg_coords) > 0 and random.random() < foreground_prob:
            centre = fg_coords[random.randint(0, len(fg_coords) - 1)]
        else:
            centre = None
    else:
        centre = fg_coords.mean(axis=0).round().astype(int) if len(fg_coords) > 0 else None

    for axis in range(3):
        room = max(shape[axis] - patch[axis], 0)
        if centre is not None:
            o = int(np.clip(int(centre[axis]) - patch[axis] // 2, 0, room))
        elif is_training:
            o = random.randint(0, room)
        else:
            o = room // 2
        origin.append(o)
    return tuple(origin)  # type: ignore[return-value]


class BraTSPatchGenerator(tf.keras.utils.Sequence):
    """Yields (1, D, H, W, 4) image patches and (1, D, H, W, 3) [WT,TC,ET] targets."""

    def __init__(
        self,
        cases: List[Dict[str, str]],
        cache_dir: Optional[str],
        batch_size: int = 1,
        patch_size: Tuple[int, int, int] = (128, 128, 128),
        is_training: bool = True,
        samples_per_case: int = 1,
        foreground_prob: float = 0.67,
        synthetic_mode: bool = False,
        num_synthetic_samples: int = 10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.cases = cases
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.is_training = is_training
        self.foreground_prob = foreground_prob
        self.synthetic_mode = synthetic_mode
        n = num_synthetic_samples if synthetic_mode else len(cases)
        reps = samples_per_case if is_training else 1
        self.indices = np.tile(np.arange(n), reps)
        if is_training:
            np.random.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.indices) / self.batch_size))

    def on_epoch_end(self):
        if self.is_training:
            np.random.shuffle(self.indices)

    def _synthetic(self, seed: int):
        rng = np.random.default_rng(seed)
        pd, ph, pw = self.patch_size
        zz, yy, xx = np.ogrid[:pd, :ph, :pw]
        c = (pd // 2, ph // 2, pw // 2)
        dist2 = (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2
        seg = np.zeros((pd, ph, pw), dtype=np.int32)
        seg[dist2 <= max(pd // 4, 6) ** 2] = 2
        seg[dist2 <= max(pd // 6, 4) ** 2] = 4
        seg[dist2 <= max(pd // 10, 2) ** 2] = 1
        lbl = convert_brats_labels_to_subregions(seg)
        img = rng.normal(0.0, 0.25, size=(pd, ph, pw, 4)).astype(np.float32)
        img[..., 0] += 1.5 * lbl[..., 0]
        img[..., 1] += 1.2 * (seg == 2)
        img[..., 2] += 2.0 * lbl[..., 2]
        img[..., 3] -= 0.8 * lbl[..., 1]
        return img, lbl

    def _real(self, case: Dict[str, str]):
        img, seg, fg = load_cached_case(self.cache_dir, case["case_id"], mmap=True)
        shape = tuple(int(s) for s in img.shape[:3])
        o = sample_patch_origin(shape, self.patch_size, fg, self.is_training, self.foreground_prob)
        sl = tuple(slice(o[a], o[a] + self.patch_size[a]) for a in range(3))
        img_p = np.asarray(img[sl], dtype=np.float32)
        seg_p = np.asarray(seg[sl])
        img_p = pad_to_min_size(img_p, self.patch_size)
        seg_p = pad_to_min_size(seg_p, self.patch_size)
        lbl_p = labels_to_subregions_uint8(seg_p)
        if self.is_training:
            for axis in (0, 1, 2):
                if random.random() < 0.5:
                    img_p = np.flip(img_p, axis=axis)
                    lbl_p = np.flip(lbl_p, axis=axis)
            img_p, lbl_p = np.ascontiguousarray(img_p), np.ascontiguousarray(lbl_p)
        return img_p, lbl_p

    def __getitem__(self, idx: int):
        ids = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        xs, ys = [], []
        for i in ids:
            if self.synthetic_mode:
                x, y = self._synthetic(seed=int(i) + 100)
            else:
                x, y = self._real(self.cases[int(i)])
            xs.append(x)
            ys.append(y)
        return np.stack(xs, 0), np.stack(ys, 0)


# ==============================================================================
# 4. LR schedule
# ==============================================================================

def make_lr_schedule(initial_lr: float, decay_every: int, factor: float, min_lr: float):
    def schedule(epoch: int, current_lr: float) -> float:
        return float(max(initial_lr * (factor ** (epoch // decay_every)), min_lr))
    return schedule


# ==============================================================================
# 5. Full-volume sliding-window inference + BraTS-style metrics
# ==============================================================================

def gaussian_importance_map(patch: Tuple[int, int, int], sigma_scale: float = 0.125) -> np.ndarray:
    axes = []
    for p in patch:
        x = np.arange(p, dtype=np.float32) - (p - 1) / 2.0
        axes.append(np.exp(-0.5 * (x / (p * sigma_scale)) ** 2))
    g = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return np.maximum(g / g.max(), 1e-3).astype(np.float32)


def _tile_starts(dim: int, patch: int, stride: int) -> List[int]:
    if dim <= patch:
        return [0]
    starts = list(range(0, dim - patch + 1, stride))
    if starts[-1] != dim - patch:
        starts.append(dim - patch)
    return starts


def sliding_window_predict(
    model: tf.keras.Model,
    image: np.ndarray,
    patch_size: Tuple[int, int, int],
    overlap: float = 0.25,
) -> np.ndarray:
    """image: (D,H,W,4) float32  ->  probabilities (D,H,W,3). The network input shape is
    fixed to `patch_size`, so the volume is tiled and Gaussian-weighted-averaged."""
    orig_shape = image.shape[:3]
    padded = pad_to_min_size(image, patch_size)
    D, H, W = padded.shape[:3]
    stride = tuple(max(1, int(round(p * (1.0 - overlap)))) for p in patch_size)
    weights = gaussian_importance_map(patch_size)[..., None]

    acc = np.zeros((D, H, W, 3), dtype=np.float32)
    norm = np.zeros((D, H, W, 1), dtype=np.float32)
    for d0 in _tile_starts(D, patch_size[0], stride[0]):
        for h0 in _tile_starts(H, patch_size[1], stride[1]):
            for w0 in _tile_starts(W, patch_size[2], stride[2]):
                sl = (slice(d0, d0 + patch_size[0]), slice(h0, h0 + patch_size[1]), slice(w0, w0 + patch_size[2]))
                patch = padded[sl][None].astype(np.float32)
                if not patch.any():           # pure background tile: skip, prediction = 0
                    norm[sl] += weights
                    continue
                prob = np.asarray(model.predict_on_batch(patch))[0].astype(np.float32)
                acc[sl] += prob * weights
                norm[sl] += weights
    out = acc / np.maximum(norm, 1e-8)
    return out[: orig_shape[0], : orig_shape[1], : orig_shape[2]]


def brats_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice in %, BraTS convention: both empty -> 100, one empty -> 0."""
    p, g = pred.astype(bool), gt.astype(bool)
    ps, gs = int(p.sum()), int(g.sum())
    if ps == 0 and gs == 0:
        return 100.0
    if ps == 0 or gs == 0:
        return 0.0
    return 200.0 * float((p & g).sum()) / (ps + gs)


def evaluate_full_volumes(
    model: tf.keras.Model,
    cases: List[Dict[str, str]],
    cache_dir: str,
    patch_size: Tuple[int, int, int],
    overlap: float,
    max_cases: int = 0,
    out_csv: Optional[str] = None,
) -> Dict[str, float]:
    """Metrics on the brain-cropped volume. Everything outside the crop is background in both
    prediction and ground truth, so Dice and HD are identical to full-volume values."""
    use = cases[:max_cases] if max_cases > 0 else cases
    dsc = {r: [] for r in REGION_NAMES}
    hd = {r: [] for r in REGION_NAMES}
    rows = ["case_id," + ",".join(f"DSC_{r}" for r in REGION_NAMES) + "," + ",".join(f"HD95_{r}" for r in REGION_NAMES)]

    for i, case in enumerate(use):
        img, seg, _ = load_cached_case(cache_dir, case["case_id"], mmap=False)
        probs = sliding_window_predict(model, img.astype(np.float32), patch_size, overlap)
        gt = labels_to_subregions_uint8(seg)
        row_d, row_h = [], []
        for c, r in enumerate(REGION_NAMES):
            pm, gm = probs[..., c] > 0.5, gt[..., c] > 0.5
            d, h = brats_dice(pm, gm), compute_hausdorff_distance_3d(pm, gm, percentile=95.0)
            dsc[r].append(d)
            hd[r].append(h)
            row_d.append(d)
            row_h.append(h)
        rows.append(case["case_id"] + "," + ",".join(f"{v:.3f}" for v in row_d + row_h))
        print(f"[eval] {i + 1}/{len(use)} {case['case_id']}  DSC WT/TC/ET = "
              + " / ".join(f"{v:.1f}" for v in row_d), flush=True)

    res = {f"DSC_{r}": float(np.mean(dsc[r])) for r in REGION_NAMES}
    res.update({f"HD95_{r}": float(np.mean(hd[r])) for r in REGION_NAMES})
    res["DSC_Avg"] = float(np.mean([res[f"DSC_{r}"] for r in REGION_NAMES]))
    res["HD95_Avg"] = float(np.mean([res[f"HD95_{r}"] for r in REGION_NAMES]))

    print("\n" + "=" * 72)
    print(f"UTriGate-Net full-volume evaluation on {len(use)} validation cases")
    print("-" * 72)
    print("DSC (%) | " + " | ".join(f"{r}: {res[f'DSC_{r}']:6.2f}" for r in REGION_NAMES) + f" | Avg: {res['DSC_Avg']:6.2f}")
    print("HD95 mm | " + " | ".join(f"{r}: {res[f'HD95_{r}']:6.2f}" for r in REGION_NAMES) + f" | Avg: {res['HD95_Avg']:6.2f}")
    print("=" * 72 + "\n")
    if out_csv:
        with open(out_csv, "w") as f:
            f.write("\n".join(rows) + "\n")
    return res


# ==============================================================================
# 6. Main
# ==============================================================================

def configure_gpu() -> None:
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:  # pragma: no cover
            print("[warn] could not set memory growth:", e)
    print("[info] GPUs visible to TensorFlow:", tf.config.list_physical_devices("GPU") or "NONE (training on CPU!)")


def main():
    ap = argparse.ArgumentParser(description="Train / evaluate UTriGate-Net on BraTS 2019/2020 (TF/Keras 3).")
    ap.add_argument("--data_dir", type=str, default=None,
                    help="Folder scanned recursively for BraTS cases (e.g. .../MICCAI_BraTS_2019_Data_Training "
                         "or /kaggle/input/<dataset>).")
    ap.add_argument("--output_dir", type=str, default="./checkpoints_utrigate_net")
    ap.add_argument("--cache_dir", type=str, default=None,
                    help="Where to store the brain-cropped float16 cache (default: <output_dir>/cache). "
                         "~35 MB per case, so ~12 GB for BraTS 2019.")
    ap.add_argument("--patch_size", type=int, nargs=3, default=[128, 128, 128], help="Paper: 128 128 128.")
    ap.add_argument("--filters", type=int, nargs=6, default=[8, 16, 32, 64, 128, 256], help="Paper: 8 16 32 64 128 256.")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--samples_per_case", type=int, default=1, help="Patches drawn per training case per epoch.")
    ap.add_argument("--max_cases", type=int, default=0, help="Limit number of cases (debugging). 0 = all.")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr_decay_every", type=int, default=10)
    ap.add_argument("--min_lr", type=float, default=1e-6, help="Floor for the step schedule (paper: none).")
    ap.add_argument("--lambda_entropy", type=float, default=0.1)
    ap.add_argument("--paper_exact_weights", action="store_true",
                    help="Use Eq. (13) class weights exactly as printed (unstable when a class is absent).")
    ap.add_argument("--mixed_precision", action="store_true")
    ap.add_argument("--low_vram", action="store_true",
                    help="Preset for ~4 GB GPUs: patch 64^3, filters 4 8 16 32 64 128, mixed precision.")
    ap.add_argument("--overlap", type=float, default=0.25, help="Sliding-window overlap for evaluation.")
    ap.add_argument("--eval_max_cases", type=int, default=0, help="Limit final evaluation cases (0 = all validation cases).")
    ap.add_argument("--eval_only", action="store_true", help="Skip training; load best weights and evaluate.")
    ap.add_argument("--synthetic", action="store_true", help="Synthetic phantom data (pipeline smoke test only).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.low_vram:
        args.patch_size = [64, 64, 64]
        args.filters = [4, 8, 16, 32, 64, 128]
        args.mixed_precision = True

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    configure_gpu()
    if args.mixed_precision:
        import keras
        keras.mixed_precision.set_global_policy("mixed_float16")

    patch_size = tuple(args.patch_size)
    cache_dir = args.cache_dir or os.path.join(args.output_dir, "cache")

    print("[config]", json.dumps({k: v for k, v in vars(args).items()}, default=str))
    if tuple(args.patch_size) != (128, 128, 128) or tuple(args.filters) != (8, 16, 32, 64, 128, 256):
        print("[note] patch size / filters differ from the paper (128^3, 8-256): results are NOT directly comparable.")
    if any(p % 32 for p in patch_size):
        sys.exit("patch_size must be divisible by 32 (six levels, five stride-2 downsamplings).")

    # ---- data -----------------------------------------------------------------------------
    if args.synthetic:
        print("[info] SYNTHETIC mode: pipeline smoke test, not a real training run.")
        train_gen = BraTSPatchGenerator([], None, args.batch_size, patch_size, True, synthetic_mode=True, num_synthetic_samples=4)
        val_gen = BraTSPatchGenerator([], None, args.batch_size, patch_size, False, synthetic_mode=True, num_synthetic_samples=2)
        val_cases: List[Dict[str, str]] = []
    else:
        all_cases = discover_brats_cases(args.data_dir) if args.data_dir else []
        if not all_cases:
            sys.exit(f"No BraTS cases found under {args.data_dir!r}. Pass --data_dir pointing at the extracted "
                     "dataset (folders containing *_flair, *_t1, *_t1ce, *_t2, *_seg .nii/.nii.gz). "
                     "Use --synthetic for a pipeline smoke test.")
        random.Random(args.seed).shuffle(all_cases)
        if args.max_cases > 0:
            all_cases = all_cases[: max(args.max_cases, 2)]
        split = max(1, int(0.8 * len(all_cases)))
        train_cases, val_cases = all_cases[:split], all_cases[split:]
        print(f"[info] {len(all_cases)} cases -> {len(train_cases)} train / {len(val_cases)} val (8:2)")
        build_cache(all_cases, cache_dir)
        with open(os.path.join(args.output_dir, "split.json"), "w") as f:
            json.dump({"train": [c["case_id"] for c in train_cases], "val": [c["case_id"] for c in val_cases]}, f, indent=1)
        train_gen = BraTSPatchGenerator(train_cases, cache_dir, args.batch_size, patch_size, True, args.samples_per_case)
        val_gen = BraTSPatchGenerator(val_cases, cache_dir, args.batch_size, patch_size, False)

    # ---- model ----------------------------------------------------------------------------
    model = build_utrigate_net(input_shape=(*patch_size, 4), num_classes=3,
                               encoder_filters=tuple(args.filters), dropout_rate=0.1)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=URWLoss(lambda_entropy=args.lambda_entropy, paper_exact_weights=args.paper_exact_weights),
        metrics=[dsc_wt, dsc_tc, dsc_et, dsc_avg],
    )
    print(f"[info] parameters: {model.count_params():,}")
    best_path = os.path.join(args.output_dir, "utrigate_net_best.weights.h5")

    # ---- training -------------------------------------------------------------------------
    if not args.eval_only:
        callbacks = [
            tf.keras.callbacks.LearningRateScheduler(
                make_lr_schedule(args.lr, args.lr_decay_every, 0.5, args.min_lr), verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=False, verbose=1),
            tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_dsc_avg", mode="max",
                                               save_best_only=True, save_weights_only=True, verbose=1),
            tf.keras.callbacks.ModelCheckpoint(os.path.join(args.output_dir, "utrigate_net_last.weights.h5"),
                                               save_weights_only=True),
            tf.keras.callbacks.CSVLogger(os.path.join(args.output_dir, "training_history.csv"), append=True),
        ]
        model.fit(train_gen, validation_data=val_gen, epochs=args.epochs, callbacks=callbacks)

    # ---- final evaluation on full volumes with the BEST checkpoint --------------------------
    if os.path.exists(best_path):
        model.load_weights(best_path)
        print(f"[info] loaded best checkpoint: {best_path}")
    if args.synthetic:
        print("[info] synthetic run finished (full-volume evaluation skipped).")
        return
    res = evaluate_full_volumes(model, val_cases, cache_dir, patch_size, args.overlap,
                                args.eval_max_cases, os.path.join(args.output_dir, "val_metrics_per_case.csv"))
    with open(os.path.join(args.output_dir, "val_metrics.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()