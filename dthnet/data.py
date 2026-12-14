from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load(path):
    with np.load(path, allow_pickle=False) as arrays:
        if "features" not in arrays or "xyz" not in arrays:
            raise ValueError(f"{path} requires features [N,6] and xyz [N,3]")
        out = {k: arrays[k] for k in ("xyz", "features", "semantic", "instance") if k in arrays}
    xyz, x = out["xyz"], out["features"]
    if xyz.shape != (len(xyz), 3) or x.shape != (len(xyz), 6) or len(xyz) < 32:
        raise ValueError(f"Invalid block dimensions in {path}")
    if not np.isfinite(xyz).all() or not np.isfinite(x).all():
        raise ValueError(f"Nonfinite model input in {path}")
    out["features"] = np.ascontiguousarray(x, dtype=np.float32)
    out["xyz"] = np.ascontiguousarray(xyz, dtype=np.float64)
    for name in ("semantic", "instance"):
        if name in out:
            y = out[name]
            if y.shape != (len(xyz),) or not np.issubdtype(y.dtype, np.integer):
                raise ValueError(f"Invalid {name} in {path}")
            out[name] = y.astype(np.int64, copy=False)
    if "semantic" in out and not np.isin(out["semantic"], [-1, 0, 1]).all():
        raise ValueError("Expected semantic labels -1, 0, 1")
    return out


def split_files(root, subset):
    files = sorted((Path(root) / subset).glob("*/*.npz"))
    if not files:
        raise ValueError(f"No files found in {root}/{subset}/stage/*.npz")
    return files


def assert_separate(root):
    ids = {}
    for s in ("train", "val", "test"):
        for p in (Path(root) / s).glob("*/*.npz"):
            if ids.setdefault(p.stem, s) != s:
                raise ValueError(f"Spatial leakage for {p.stem}")


class TrainSet(Dataset):
    def __init__(self, root, points=24000):
        assert_separate(root)
        self.files = split_files(root, "train")
        self.points = points

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        data = load(path)
        if "semantic" not in data:
            raise ValueError(f"Missing semantic labels in {path}")
        valid = np.flatnonzero(data["semantic"] != -1)
        if len(valid) < 32:
            raise ValueError(f"Too few valid points in {path}")
        if len(valid) >= self.points:
            sel = np.random.choice(valid, self.points, replace=False)
        else:
            sel = np.concatenate((valid, np.random.choice(valid, self.points - len(valid))))
            np.random.shuffle(sel)
        return tuple(torch.from_numpy(data[key][sel]) for key in ("features", "xyz", "semantic"))
