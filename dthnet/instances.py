import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from sklearn.cluster import DBSCAN


def cluster(xyz, semantic, factor=3.0):
    if factor <= 0:
        raise ValueError("Spacing multiplier must be positive")
    ids = np.zeros(len(xyz), dtype=np.int64)
    keep = semantic == 1
    pts = np.asarray(xyz[keep], dtype=np.float64)
    ids[keep] = -1
    if len(pts) < 5:
        return ids, None
    spacing = cKDTree(pts[:, :2]).query(pts[:, :2], k=2)[0][:, 1].mean()
    if spacing <= 0:
        return ids, None
    eps = float(factor * spacing)
    labels = DBSCAN(eps=eps, min_samples=5, algorithm="kd_tree").fit_predict(pts)
    ids[keep] = np.where(labels < 0, -1, labels + 1)
    return ids, eps


def hull_volume(xyz):
    if len(xyz) < 4:
        return None
    xyz = np.asarray(xyz, dtype=np.float64)
    pts = xyz - xyz.mean(0)
    try:
        hull = ConvexHull(pts)
    except QhullError:
        return None
    origin = pts[hull.vertices].mean(0)
    a, b, c = (pts[hull.simplices] - origin).transpose(1, 0, 2)
    return float(np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))).sum() / 6)


def volumes(xyz, ids):
    return {int(i): hull_volume(xyz[ids == i]) for i in np.unique(ids[ids > 0])}
