from dataclasses import dataclass

import numpy as np
import torch
from numba import njit
from scipy.spatial import cKDTree


@njit(cache=True, nogil=True)
def fps(points, size):
    n = len(points)
    if not 1 <= size <= n:
        raise ValueError("Invalid FPS size")
    center = np.zeros(3)
    for i in range(n):
        center += points[i]
    center /= n
    far = -1.0
    current = 0
    for i in range(n):
        d = 0.0
        for j in range(3):
            d += (points[i, j] - center[j]) ** 2
        if d > far:
            far, current = d, i
    result = np.empty(size, np.int64)
    nearest = np.full(n, np.inf)
    for s in range(size):
        result[s] = current
        nearest[current] = -1.0
        x, y, z = points[current]
        far = -1.0
        for i in range(n):
            d = (points[i, 0] - x) ** 2 + (points[i, 1] - y) ** 2 + (points[i, 2] - z) ** 2
            nearest[i] = min(nearest[i], d)
            if nearest[i] > far:
                far, current = nearest[i], i
    return result


def neighbors(xyz, centers, k):
    k = min(k, len(xyz) - 1)
    if k < 1:
        raise ValueError("Need at least two support points")
    idx = cKDTree(xyz).query(xyz[centers], k=k + 1)[1]
    keep = idx != centers[:, None]
    keep[:, -1] = keep[:, :-1].sum(1) < k
    return idx[keep].reshape(len(centers), k)


@njit(cache=True)
def widest(xyz, ids, a, b):
    axis = 0
    best = -1.0
    for j in range(3):
        lo = hi = xyz[ids[a], j]
        for i in range(a + 1, b):
            x = xyz[ids[i], j]
            lo = min(x, lo)
            hi = max(x, hi)
        if hi - lo > best:
            axis, best = j, hi - lo
    return axis


@njit(cache=True, nogil=True)
def kd_trees(xyz, roots, knn):
    n, k = knn.shape
    order = np.empty((n, k + 1), np.int64)
    parents = np.zeros_like(order)
    depth = np.zeros_like(order)
    queue = np.empty((k, 3), np.int64)
    ids = np.empty(k, np.int64)
    for row in range(n):
        root = roots[row]
        order[row, 0] = root
        axis = widest(xyz, knn[row], 0, k)
        pos = 0
        for side in range(2):
            for j in knn[row]:
                if (xyz[j, axis] >= xyz[root, axis]) == (side == 1):
                    ids[pos] = j
                    pos += 1
            if side == 0:
                split = pos
        end = 0
        if split:
            queue[end, 0], queue[end, 1], queue[end, 2] = 0, split, 0
            end += 1
        if split < k:
            queue[end, 0], queue[end, 1], queue[end, 2] = split, k, 0
            end += 1
        for t in range(k):
            a, b, p = queue[t]
            if b - a > 1:
                axis = widest(xyz, ids, a, b)
                for u in range(a + 1, b):
                    key = ids[u]
                    v = u
                    while v > a and xyz[ids[v - 1], axis] > xyz[key, axis]:
                        ids[v] = ids[v - 1]
                        v -= 1
                    ids[v] = key
            m = (a + b) // 2
            order[row, t + 1] = ids[m]
            parents[row, t + 1] = p
            depth[row, t + 1] = depth[row, p] + 1
            if m > a:
                queue[end, 0], queue[end, 1], queue[end, 2] = a, m, t + 1
                end += 1
            if b > m + 1:
                queue[end, 0], queue[end, 1], queue[end, 2] = m + 1, b, t + 1
                end += 1
    return order, parents, depth


def tensor(x, device):
    return torch.as_tensor(np.ascontiguousarray(x), device=device)


class Layout:
    def __init__(self, parents, depth, device):
        n, w = parents.shape
        flat = depth.ravel()
        levels = int(flat.max())
        starts = np.flatnonzero(np.diff(flat, prepend=-1))
        starts = starts[flat[starts] != 0]
        ends = np.flatnonzero(np.diff(flat, append=-1))
        ends = ends[flat[ends] != 0]
        lengths = ends - starts + 1
        rank = np.argsort(-lengths, kind="stable")
        seq = starts[rank]
        sizes = np.bincount(lengths)[::-1].cumsum()[::-1][1:]
        packed = np.concatenate([seq[:count] + t for t, count in enumerate(sizes)])
        inv = np.empty(n * w, dtype=np.int64)
        inv[packed] = np.arange(len(packed))
        inv[::w] = np.arange(n) + len(packed)
        self.packed = tensor(packed, device)
        self.sizes = sizes.tolist()
        self.restore = tensor(inv, device)
        self.last = tensor(ends, device)
        mask = np.arange(levels + 1)[None, :] > depth[:, -1:]
        self.mask = tensor(mask, device)
        self.valid = tensor(np.flatnonzero(~mask[:, 1:]), device)
        parent = (parents + np.arange(n)[:, None] * w).ravel()
        child = np.flatnonzero(flat)
        first = child[np.diff(parent[child], prepend=-1) != 0]
        last = child[np.diff(parent[child], append=-1) != 0]
        pair = first != last
        self.pairs = tensor(np.stack((parent[first[pair]], first[pair], last[pair])), device)
        pair_id = pair.cumsum() - 1
        nodes = [np.flatnonzero(flat == d) for d in range(levels + 1)]
        local = np.empty_like(flat)
        for ids in nodes:
            local[ids] = np.arange(len(ids))
        self.bottom = tensor(nodes[-1], device)
        self.layers = []
        for d in reversed(range(levels)):
            take = flat[first] == d + 1
            a, b = first[take], last[take]
            items = (
                nodes[d],
                local[parent[a]],
                local[a],
                local[b],
                pair_id[take & pair],
                np.flatnonzero(pair[take]),
            )
            self.layers.append(tuple(tensor(x, device) for x in items))


@dataclass
class Patch:
    root: torch.Tensor
    knn: torch.Tensor
    kd: torch.Tensor
    spatial: Layout
    ranked: Layout


def patches(xyz, centers, k, chunk, device, knn=None, kd=None):
    if knn is None:
        knn = neighbors(xyz, centers, k)
    if kd is None:
        kd = kd_trees(xyz, centers, knn)
    order, parent, depth = kd
    w = knn.shape[1] + 1
    j = np.arange(w)
    result = []
    rank_cache = {}
    for start in range(0, len(centers), chunk):
        s = slice(start, start + chunk)
        n = len(centers[s])
        if n not in rank_cache:
            rank_cache[n] = Layout(
                np.tile(np.maximum(0, (j - 1) // 2), (n, 1)),
                np.tile(np.floor(np.log2(j + 1)).astype(int), (n, 1)),
                device,
            )
        result.append(
            Patch(
                tensor(centers[s], device),
                tensor(knn[s], device),
                tensor(order[s], device),
                Layout(parent[s], depth[s], device),
                rank_cache[n],
            )
        )
    return result


def interpolation(coarse, fine, device):
    n = min(3, len(coarse))
    d, i = cKDTree(coarse).query(fine, k=list(range(1, n + 1)))
    exact = d == 0
    weights = np.where(exact.any(axis=1, keepdims=True), exact, 1 / np.maximum(d, 1e-12))
    weights /= weights.sum(axis=1, keepdims=True)
    return tensor(i, device), tensor(weights.astype(np.float32), device)


def interpolate(features, mapping):
    ids, weights = mapping
    return torch.bmm(weights[:, None, :].to(features.dtype), features[ids]).squeeze(1)


@njit(cache=True, nogil=True)
def bounded_fps(points, size, order):
    n = len(points)
    if size < 1 or size > n:
        raise ValueError("Invalid FPS size")
    first = fps(points, 1)[0]
    width = 64
    count = (n + width - 1) // width
    low = np.full((count, 3), np.inf)
    high = np.full((count, 3), -np.inf)
    for t in range(n):
        for j in range(3):
            low[t // width, j] = min(low[t // width, j], points[order[t], j])
            high[t // width, j] = max(high[t // width, j], points[order[t], j])
    radii = np.full(count, np.inf)
    winners = np.zeros(count, np.int64)
    nearest = np.full(n, np.inf)
    result = np.empty(size, np.int64)
    current = first
    for s in range(size):
        result[s] = current
        nearest[current] = -1.0
        best = -1.0
        winner = n
        x, y, z = points[current]
        for b in range(count):
            bound = 0.0
            for j in range(3):
                val = points[current, j]
                bound += max(0.0, low[b, j] - val, val - high[b, j]) ** 2
            if bound <= radii[b]:
                far = -1.0
                owner = n
                for t in range(b * width, min((b + 1) * width, n)):
                    idx = order[t]
                    d = (points[idx, 0] - x) ** 2 + (points[idx, 1] - y) ** 2 + (points[idx, 2] - z) ** 2
                    v = min(nearest[idx], d)
                    nearest[idx] = v
                    if v > far or (v == far and idx < owner):
                        far, owner = v, idx
                radii[b] = far
                winners[b] = owner
            if radii[b] > best or (radii[b] == best and winners[b] < winner):
                best, winner = radii[b], winners[b]
        current = winner
    return result


def spatial_fps(points, size):
    if len(points) < 1024:
        return fps(points, size)
    order = points[:, 0].argsort(kind="stable")
    stripe = max(64, round(np.sqrt(len(points) / 64)) * 64)
    for i in range(0, len(points), stripe):
        part = order[i : i + stripe]
        part[:] = part[points[part, 1].argsort(kind="stable")]
    return bounded_fps(points, size, order)
