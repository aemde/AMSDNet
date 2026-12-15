import os
import random
import hashlib
from pathlib import Path
from typing import Tuple, List, Optional, Union
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".ppm", ".bmp", ".gif"}


def center_pad_pil(img: Image.Image, target_size: Tuple[int, int], fill: int = 0, resample=Image.Resampling.BILINEAR) -> Image.Image:
    """Center pads PIL image to target_size (H, W) maintaining original aspect ratio."""
    th, tw = int(target_size[0]), int(target_size[1])
    w, h = img.size
    if h > th or w > tw:
        # If image exceeds target size, resize keeping aspect ratio
        img.thumbnail((tw, th), resample)
        w, h = img.size

    out = Image.new(img.mode, (tw, th), color=fill)
    left = (tw - w) // 2
    top = (th - h) // 2
    out.paste(img, (left, top))
    return out


def resolve_data_dir(data_dir: Optional[str] = None, dataset_name: str = "DRIVE") -> Path:
    """Auto-detects dataset directory across Local, Google Drive, and Google Colab environments."""
    if data_dir and data_dir.strip().lower() != "auto":
        p = Path(data_dir)
        if p.exists():
            return p

    name_variants = [f"{dataset_name}_FIXED", dataset_name, dataset_name.lower(), dataset_name.upper()]
    base_dirs = [
        Path("/content/AMSDNet_Datasets"),
        Path("/content/drive/MyDrive/Dataset"),
        Path("/content/drive/MyDrive/dataset"),
        Path("G:/My Drive/Dataset"),
        Path("/content"),
        Path("./data"),
        Path("../data"),
        Path("./dataset"),
    ]

    for base in base_dirs:
        for nv in name_variants:
            cand = base / nv
            if cand.exists() and cand.is_dir():
                return cand

    # Default fallback
    return Path(f"./data/{dataset_name}")


class RetinalVesselDataset(Dataset):
    """Retinal Vessel Segmentation Dataset supporting DRIVE, STARE, and CHASE_DB1.
    
    Adheres strictly to the E27 experimental protocol:
    - 3-way split: 'train', 'val', 'test'
    - Deterministic 80/20 train/val partition of training cohort (seed=3407)
    - Center-padding to canonical canvas: 608x608 for DRIVE, 704x704 for STARE
    - Random crop 288x288 during training, full padded canvas during validation/inference
    - Vessel-safe photometric and geometric augmentations
    - Proper FOV mask pairing for official competition evaluation
    """

    def __init__(
        self,
        root: Union[str, Path, None] = None,
        data_root: Union[str, Path, None] = None,
        dataset_name: str = "DRIVE",
        split: str = "train",
        input_size: Tuple[int, int] = (608, 608),
        crop_size: Optional[int] = 288,
        augment: bool = False,
        val_ratio: float = 0.2,
        seed: int = 3407,
        patches_per_image: int = 1,
        require_fov: bool = False,
        deterministic_sampling: bool = False,
        data_seed: Optional[int] = None,
        sample_ids: Optional[List[Union[str, int]]] = None,
    ):
        super().__init__()
        target_root = data_root if data_root is not None else root
        if target_root is None:
            target_root = "./data"
        self.root = Path(target_root)
        self.dataset_name = dataset_name.upper()
        self.split = split.lower()
        self.input_size = tuple(input_size)
        self.crop_size = crop_size if self.split == "train" else None
        self.augment = augment and (self.split == "train")
        self.seed = seed
        self.patches_per_image = int(patches_per_image) if self.split == "train" else 1
        if self.patches_per_image < 1:
            raise ValueError("patches_per_image must be >= 1")
        self.require_fov = bool(require_fov)
        # v3 opt-in only. Legacy and v2 experiment behavior remains unchanged
        # until YAML dataset.data_rng_mode explicitly selects indexed_v3.
        self.deterministic_sampling = bool(deterministic_sampling and self.split == "train")
        self.data_seed = int(seed if data_seed is None else data_seed)
        self.sample_ids = [str(s) for s in sample_ids] if sample_ids is not None else None
        self.epoch = 1

        self.samples = self._load_samples(val_ratio=val_ratio)
        if self.require_fov and self.dataset_name == "DRIVE":
            missing = [s["id"] for s in self.samples if s["fov_path"] is None]
            if missing:
                raise FileNotFoundError(
                    f"Missing FOV mask for {self.dataset_name}/{self.split}: {missing}"
                )

    def _load_samples(self, val_ratio: float) -> List[dict]:
        root = self.root
        if (root / self.dataset_name).exists():
            root = root / self.dataset_name

        # Detect pre-partitioned datasets (e.g. STARE, CHASE_DB1 with separate train/ and val/ folders)
        has_train_dir = any((root / d).is_dir() for d in ["train", "training"])
        has_val_dir = any((root / d).is_dir() for d in ["val", "valid", "validation"])
        has_test_dir = any((root / d).is_dir() for d in ["test", "testing"])

        if has_train_dir and (has_val_dir or has_test_dir) and not ((root / "training").exists() and (root / "test").exists() and not has_val_dir):
            # Dataset has explicit train and val/test directories
            is_cohort_split = False
            if self.split in {"train", "training"}:
                search_dirs = [root / "train", root / "training"]
            elif self.split in {"val", "valid", "validation"}:
                search_dirs = [root / "val", root / "valid", root / "validation", root / "test"]
            else:  # 'test'
                search_dirs = [root / "test", root / "testing", root / "val", root / "valid"]
        else:
            is_cohort_split = self.split in {"train", "val"}
            # Search directories supporting official DRIVE, kaggle, and flat layouts
            if is_cohort_split:
                search_dirs = [
                    root / "training",
                    root / "train",
                    root / self.split,
                    root,
                ]
            else:
                search_dirs = [
                    root / "test",
                    root / "testing",
                    root / "val",
                    root / self.split,
                    root,
                ]

        img_dir, lbl_dir, fov_dir = None, None, None
        for base in search_dirs:
            if not base.exists() or not base.is_dir():
                continue
            for d in base.iterdir():
                if not d.is_dir():
                    continue
                name = d.name.lower()
                if any(k in name for k in ["image", "images", "input"]) and not img_dir:
                    img_dir = d
                elif any(k in name for k in ["1st_manual", "manual", "label", "labels", "groundtruth", "gt"]) and not lbl_dir:
                    lbl_dir = d
                elif any(k in name for k in ["mask", "masks", "fov"]) and not fov_dir:
                    fov_dir = d

        if img_dir is None:
            # Flat directory structure fallback across all candidate search_dirs
            img_files, lbl_files, fov_files = [], [], []
            for base in search_dirs:
                if not base.exists() or not base.is_dir():
                    continue
                b_imgs = sorted([p for p in base.glob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS and not any(k in p.name.lower() for k in ["manual", "mask", "label", "gt", ".ah", ".vk", "_ah", "_vk"])])
                b_lbls = sorted([p for p in base.glob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS and any(k in p.name.lower() for k in ["manual", "label", "gt", "ah", "vk"])])
                b_fovs = sorted([p for p in base.glob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS and any(k in p.name.lower() for k in ["mask", "fov"])])
                if b_imgs and b_lbls:
                    img_files, lbl_files, fov_files = b_imgs, b_lbls, b_fovs
                    break
        else:
            img_files = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
            lbl_files = sorted([p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]) if lbl_dir else []
            fov_files = sorted([p for p in fov_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]) if fov_dir else []

        def _sample_key(p: Path) -> str:
            name = p.stem.lower()
            for token in ["_training", "_test", "_manual1", "_training_mask", "_test_mask", "_mask", ".ah", "_label", "_input"]:
                name = name.replace(token, "")
            num = "".join(ch for ch in name if ch.isdigit())
            return num if num else name

        lbl_map = {_sample_key(p): p for p in lbl_files}
        fov_map = {_sample_key(p): p for p in fov_files}

        paired = []
        for img_p in img_files:
            k = _sample_key(img_p)
            lbl_p = lbl_map.get(k)
            fov_p = fov_map.get(k)
            if lbl_p:
                paired.append({"id": img_p.stem, "stem": img_p.stem, "key": k, "image_path": img_p, "label_path": lbl_p, "fov_path": fov_p})

        if self.sample_ids is not None:
            wanted = {s.strip() for s in self.sample_ids}
            wanted_keys = {_sample_key(Path(s)) for s in self.sample_ids}
            return [
                item for item in paired
                if item["id"] in wanted or item["stem"] in wanted or item["key"] in wanted or item["key"] in wanted_keys
            ]

        if not is_cohort_split or val_ratio <= 0.0:
            return paired

        # Deterministic 80/20 train/val partition of training cohort
        rng = random.Random(self.seed)
        shuffled = list(paired)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_ratio)))

        if self.split == "val":
            return sorted(shuffled[:n_val], key=lambda x: x["id"])
        else:  # 'train'
            return sorted(shuffled[n_val:], key=lambda x: x["id"])

    def set_epoch(self, epoch: int) -> None:
        """Set 1-based epoch; call before constructing the DataLoader iterator.

        With default persistent_workers=False, worker processes receive the
        updated dataset state each epoch. This is required for indexed_v3.
        """
        if int(epoch) < 1:
            raise ValueError("epoch must be >= 1")
        self.epoch = int(epoch)

    def indexed_seed(self, index: int, epoch: Optional[int] = None) -> int:
        """Stable, worker-independent RNG seed for a virtual sample index."""
        e = self.epoch if epoch is None else int(epoch)
        if not (0 <= int(index) < len(self)) or e < 1:
            raise ValueError("invalid sample index or epoch")
        sample_id = self.samples[int(index) % len(self.samples)]["id"]
        payload = f"amsd-indexed-v3|{self.data_seed}|{e}|{int(index)}|{sample_id}".encode("utf-8")
        return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")

    def __len__(self) -> int:
        # Only train expands virtual indices; validation/test remain one full image each.
        return len(self.samples) * self.patches_per_image

    def __getitem__(self, idx: int) -> dict:
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        # Each virtual index generates a fresh stochastic crop during __getitem__.
        item = self.samples[idx % len(self.samples)]
        # Local per-index RNG: independent of model initialization, global
        # RNG usage, DataLoader worker scheduling and GPU speed.
        rng = random.Random(self.indexed_seed(idx)) if self.deterministic_sampling else random
        with Image.open(item["image_path"]) as im:
            img = im.convert("RGB")
        with Image.open(item["label_path"]) as lm:
            lbl = lm.convert("L")
        if item["fov_path"]:
            with Image.open(item["fov_path"]) as fm:
                fov = fm.convert("L")
        else:
            # Auto-generate circular FOV mask from non-black retinal region (> 12)
            arr = np.array(img)
            mask_arr = (arr.mean(axis=-1) > 12).astype(np.uint8) * 255
            fov = Image.fromarray(mask_arr, mode="L")

        # 1. Center-pad to input_size (608x608 for DRIVE, 704x704 for STARE)
        img = center_pad_pil(img, self.input_size, fill=0)
        # Nearest-neighbour preserves discrete masks if resizing is ever needed.
        lbl = center_pad_pil(lbl, self.input_size, fill=0, resample=(Image.Resampling.NEAREST if self.require_fov else Image.Resampling.BILINEAR))
        fov = center_pad_pil(fov, self.input_size, fill=0, resample=(Image.Resampling.NEAREST if self.require_fov else Image.Resampling.BILINEAR))

        # 2. Random crop for training
        if self.crop_size:
            th, tw = self.crop_size, self.crop_size
            w, h = img.size
            if w > tw and h > th:
                i = rng.randint(0, h - th)
                j = rng.randint(0, w - tw)
                img = img.crop((j, i, j + tw, i + th))
                lbl = lbl.crop((j, i, j + tw, i + th))
                fov = fov.crop((j, i, j + tw, i + th))
            else:
                img = center_pad_pil(img, (th, tw))
                lbl = center_pad_pil(lbl, (th, tw))
                fov = center_pad_pil(fov, (th, tw))

        # 3. Vessel-safe augmentations
        if self.augment:
            if rng.random() > 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                lbl = lbl.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                fov = fov.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if rng.random() > 0.5:
                img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                lbl = lbl.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                fov = fov.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if rng.random() < 0.8:
                # Brightness and contrast enhancement
                enh_b = 1.0 + rng.uniform(-0.15, 0.15)
                enh_c = 1.0 + rng.uniform(-0.15, 0.15)
                img = ImageEnhance.Brightness(img).enhance(enh_b)
                img = ImageEnhance.Contrast(img).enhance(enh_c)
            if rng.random() < 0.4:
                # Mild Gaussian blur
                img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.8)))

        # 4. Conversion to Tensors & ImageNet Normalization
        arr_img = np.array(img, dtype=np.float32) / 255.0  # [H, W, 3] in [0, 1]
        img_t = torch.from_numpy(arr_img).permute(2, 0, 1)  # [3, H, W]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_t = (img_t - mean) / std

        lbl_arr = (np.array(lbl) > 127).astype(np.float32)
        lbl_t = torch.from_numpy(lbl_arr).unsqueeze(0)  # [1, H, W]

        fov_arr = (np.array(fov) > 127).astype(bool)
        fov_t = torch.from_numpy(fov_arr).unsqueeze(0)  # [1, H, W]

        return {"image": img_t, "label": lbl_t, "fov": fov_t, "id": item["id"]}
