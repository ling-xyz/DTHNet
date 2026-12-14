import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .geometry import fps, interpolate, interpolation, kd_trees, neighbors, patches, spatial_fps, tensor


def exp0(z, c=1.0):
    t = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
    radius = math.sqrt(c) * t.norm(dim=-1, keepdim=True)
    ratio = torch.tanh(radius).clamp_max(1 - 1e-5) / radius.clamp_min(1e-12)
    return t * torch.where(radius == 0, 1.0, ratio)


def distance(x, y, c=1.0):
    a = (1 - c * x.square().sum(-1)).clamp_min(1e-8)
    b = (1 - c * y.square().sum(-1)).clamp_min(1e-8)
    return (2 / math.sqrt(c)) * torch.asinh((x - y).norm(dim=-1) * torch.sqrt(c / (a * b)))


@torch.no_grad()
def rank_order(f, patch, norms=None):
    q, x = f[patch.root].float(), f[patch.knn].float()
    scores = torch.bmm(x, q.unsqueeze(2)).squeeze(2)
    if norms is None:
        scores = scores / (q.norm(dim=1, keepdim=True) * x.norm(dim=2) + 1e-8)
    else:
        scores = scores / (norms[patch.root, None] * norms[patch.knn] + 1e-8)
    ids = scores.argsort(dim=1, descending=True, stable=True)
    return torch.cat((patch.root[:, None], patch.knn.gather(1, ids)), 1)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, root, levels, mask):
        n, d = root.shape
        h = self.heads
        seq = torch.cat((root.unsqueeze(1), levels), 1)
        q = self.q(root).view(n, h, 1, d // h)
        k, v = self.kv(seq).view(n, -1, 2, h, d // h).permute(2, 0, 3, 1, 4).unbind()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask[:, None, None, :])
        return self.norm(F.relu(self.out(out.reshape(n, d))))


class ProjectedRecurrence(nn.Module):
    def __init__(self, width, divisor):
        super().__init__()
        rank = width // divisor
        self.weight_ih_l0 = nn.Parameter(torch.empty(3 * width, width))
        self.weight_hh_l0 = nn.Parameter(torch.empty(3 * width, rank))
        self.bias_ih_l0 = nn.Parameter(torch.empty(3 * width))
        self.bias_hh_l0 = nn.Parameter(torch.empty(3 * width))
        self.reduce = nn.Linear(width, rank, bias=False)
        for p in self.parameters():
            nn.init.uniform_(p, -1 / math.sqrt(width), 1 / math.sqrt(width))
        nn.init.orthogonal_(self.reduce.weight)
        nn.init.uniform_(self.weight_hh_l0, -1 / math.sqrt(rank), 1 / math.sqrt(rank))


class TreeGCN(nn.Module):
    def __init__(self, width, heads, divisor=1):
        super().__init__()
        self.gru = (
            nn.GRU(width, width, batch_first=True)
            if divisor == 1
            else ProjectedRecurrence(width, divisor)
        )
        self.level_gate = nn.Linear(width, width)
        self.agg = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.residual = nn.Linear(width, width)

    def inputs(self, z):
        return F.linear(z, self.gru.weight_ih_l0, self.gru.bias_ih_l0)

    def hidden(self, prev):
        if isinstance(self.gru, ProjectedRecurrence):
            prev = self.gru.reduce(prev)
        return F.linear(prev, self.gru.weight_hh_l0, self.gru.bias_hh_l0)

    @staticmethod
    def step(x, gates, prev, inplace=False):
        ir, iz, it = x.chunk(3, -1)
        hr, hz, ht = gates.chunk(3, -1)
        if inplace:
            reset = (ir + hr).sigmoid_()
            update = (iz + hz).sigmoid_()
            candidate = reset.mul_(ht).add_(it).tanh_()
            return update.mul_(prev - candidate).add_(candidate)
        reset = torch.sigmoid(ir + hr)
        update = torch.sigmoid(iz + hz)
        candidate = torch.tanh(it + reset * ht)
        return candidate + update * (prev - candidate)

    def prime(self, z, share):
        x = self.inputs(z)
        if not share:
            return x
        first = self.step(x, self.gru.bias_hh_l0.to(x.dtype), 0.0)
        return x, first, self.hidden(first)

    def recurrent(self, z, cached, ids, plan, packed=False):
        seq = ids[plan.packed]
        inplace = packed and torch.is_inference_mode_enabled()
        if isinstance(cached, tuple):
            rows, first, second = cached
            head = seq[: plan.sizes[0]]
            states = [first.index_select(0, head)]
            steps = seq[len(head) :].split(plan.sizes[1:])
            for j, idx in enumerate(steps):
                prev = states[-1][: len(idx)]
                gates = second.index_select(0, head[: len(idx)]) if j == 0 else self.hidden(prev)
                states.append(self.step(rows.index_select(0, idx), gates, prev, inplace))
        else:
            states = []
            if packed:
                items = (cached.index_select(0, idx) for idx in seq.split(plan.sizes))
            else:
                rows = self.inputs(z[seq]) if cached is None else cached[seq]
                items = rows.split(plan.sizes)
            for x in items:
                prev = states[-1][: len(x)] if states else 0.0
                gates = self.hidden(prev) if states else self.gru.bias_hh_l0.to(x.dtype)
                states.append(self.step(x, gates, prev, inplace))
        roots = z[ids.view(len(plan.mask), -1)[:, 0]]
        result = torch.cat((*states, roots), 0)
        return result if packed else result[plan.restore]

    def forward(self, z, e, cached, order, plan, fuse_aggregation, packed=False, denom=None):
        ids = order.flatten()
        p, a, b = ids[plan.pairs].unbind()
        if denom is not None:
            dp = e.index_select(0, p)
            da = (dp - e.index_select(0, a)).norm(dim=-1) * torch.sqrt(1 / (denom[p] * denom[a]))
            db = (dp - e.index_select(0, b)).norm(dim=-1) * torch.sqrt(1 / (denom[p] * denom[b]))
            left = torch.sigmoid(2 * (torch.asinh(db) - torch.asinh(da)))
        else:
            dp, da, db = e[p], e[a], e[b]
            left = torch.sigmoid(distance(dp, db) - distance(dp, da))
        u = self.recurrent(z, cached, ids, plan, packed)
        last = u.index_select(0, plan.restore[plan.last]) if packed else u[plan.last]
        levels = last * torch.sigmoid(self.level_gate(last))
        n, level_count = plan.mask.shape
        levels = levels.new_zeros(n * (level_count - 1), z.size(-1)).index_copy(0, plan.valid, levels)
        child = u.index_select(0, plan.restore[plan.bottom]) if packed else u[plan.bottom]
        for nodes, parent, first, second, pid, dual in plan.layers:
            weights = left.new_ones(len(first)).index_copy(0, dual, left[pid])
            if fuse_aggregation:
                aggregated = self.agg(
                    torch.lerp(child[second], child[first], weights[:, None].to(child.dtype))
                )
            else:
                transformed = self.agg(child)
                coef = weights[:, None].to(transformed.dtype)
                if packed:
                    aggregated = coef * transformed.index_select(0, first) + (
                        1 - coef
                    ) * transformed.index_select(0, second)
                else:
                    aggregated = coef * transformed[first] + (1 - coef) * transformed[second]
            base = u.index_select(0, plan.restore[nodes]) if packed else u[nodes]
            updated = self.norm(F.relu(base[parent] + aggregated))
            child = base.index_copy(0, parent, updated.to(base.dtype))
        root = self.attn(child, levels.view(n, level_count - 1, -1), plan.mask)
        return root + F.relu(self.residual(root))


class DTHA(nn.Module):
    def __init__(self, fin, width, heads, final_stage=False, divisor=1):
        super().__init__()
        self.final_stage = final_stage
        self.proj = nn.Linear(fin, width)
        self.kd = TreeGCN(width, heads, divisor)
        self.rank = TreeGCN(width, heads, divisor)
        self.gate = nn.Linear(2 * width, 1, bias=False)
        nn.init.xavier_uniform_(self.proj.weight, gain=1 / math.sqrt(width))
        nn.init.zeros_(self.proj.bias)

    def part(self, z, e, ka, ra, ranked, patch, fast, packed, denom):
        kd = self.kd(z, e, ka, patch.kd, patch.spatial, fast and self.final_stage, packed, denom)
        rank = self.rank(z, e, ra, ranked, patch.ranked, fast and self.final_stage, packed, denom)
        gate = torch.sigmoid(self.gate(torch.cat((kd, rank), -1)))
        return gate * kd + (1 - gate) * rank

    def forward(self, f, groups, fast, recompute, packed, share):
        z = self.proj(f)
        e = exp0(z)
        denom = (1 - e.square().sum(-1)).clamp_min(1e-8) if packed else None
        norms = f.detach().float().norm(dim=1) if packed else None
        ka = self.kd.prime(z, share) if fast else None
        ra = self.rank.prime(z, share) if fast else None
        out = []
        for patch in groups:
            args = (z, e, ka, ra, rank_order(f, patch, norms), patch, fast, packed, denom)
            if recompute and self.training and torch.is_grad_enabled():
                out.append(checkpoint(self.part, *args, use_reentrant=False, preserve_rng_state=False))
            else:
                out.append(self.part(*args))
        return torch.cat(out)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(1984)
        self.fc = nn.Linear(1984, 512)
        self.tail = nn.Sequential(nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 2))

    def forward(self, maps, global_f, links, fast):
        local = [maps[0]] + [interpolate(x, link) for x, link in zip(maps[1:], links)]
        if not fast:
            full = torch.cat((*local, global_f.expand(len(local[0]), -1)), 1)
            return self.tail(self.fc(self.norm(full)))
        vl, ml = torch.var_mean(torch.cat(local, 1), dim=1, correction=0, keepdim=True)
        vg, mg = torch.var_mean(global_f, dim=1, correction=0, keepdim=True)
        r = 960 / 1984
        mu = ml * r + mg * (1 - r)
        var = vl * r + vg * (1 - r) + r * (1 - r) * (ml - mg).square()
        w = self.fc.weight * self.norm.weight
        shift = F.linear(self.norm.bias, self.fc.weight, self.fc.bias)
        chunks = w.split([64, 128, 256, 512, 1024], dim=1)
        x = F.linear(maps[0], chunks[0]) + F.linear(global_f, chunks[-1])
        for values, weight, link in zip(maps[1:], chunks[1:4], links):
            x = x + interpolate(F.linear(values, weight), link)
        pre = (x - mu * w.sum(1)) * torch.rsqrt(var + self.norm.eps) + shift
        return self.tail(pre)


class DTHNet(nn.Module):
    def __init__(
        self, k=32, heads=4, chunk=1024, fast=True, recompute=True, previous=False, recurrent_divisor=1
    ):
        super().__init__()
        if k < 1 or chunk < 1 or heads < 1 or 64 % heads:
            raise ValueError("Invalid k, heads or chunk")
        if recurrent_divisor not in (1, 2, 4):
            raise ValueError("Choose recurrent_divisor 1, 2 or 4")
        self.previous = previous
        self.k, self.chunk, self.fast, self.recompute = k, chunk, fast, recompute
        dims = (6, 64, 64, 128, 256, 512)
        self.encoder = nn.ModuleList(
            DTHA(a, b, heads, final_stage=i == len(dims) - 2, divisor=recurrent_divisor)
            for i, (a, b) in enumerate(zip(dims, dims[1:]))
        )
        self.global_mlp = nn.Sequential(nn.Linear(512, 1024), nn.ReLU())
        self.decoder = Decoder()

    def block(self, features, xyz):
        device = features.device
        full = np.arange(len(xyz))
        nn_idx = neighbors(xyz, full, self.k)
        kd = kd_trees(xyz, full, nn_idx)
        common = patches(xyz, full, self.k, self.chunk, device, nn_idx, kd)
        f = features
        packed = self.fast and not self.previous
        for j in range(2):
            f = self.encoder[j](f, common, self.fast, self.recompute, packed, packed and self.k >= 4)
        maps = [f]
        fine, links = xyz, []
        for i in range(3):
            module = self.encoder[i + 2]
            chosen = (spatial_fps if packed else fps)(xyz, max(1, len(xyz) // 4))
            if i == 0:
                groups = (
                    patches(
                        xyz,
                        chosen,
                        self.k,
                        self.chunk,
                        device,
                        nn_idx[chosen],
                        tuple(x[chosen] for x in kd),
                    )
                    if self.fast
                    else common
                )
                del common, nn_idx, kd
            else:
                centers = chosen if self.fast else np.arange(len(xyz))
                groups = patches(xyz, centers, self.k, self.chunk, device)
            f = module(
                f, groups, self.fast, self.recompute, packed, packed and self.k >= 32 and len(xyz) >= 33
            )
            if not self.fast:
                f = f[tensor(chosen, device)]
            xyz = xyz[chosen]
            links.append(interpolation(xyz, fine, device))
            maps.append(f)
        global_f = self.global_mlp(f).amax(0, keepdim=True)
        return self.decoder(maps, global_f, links, self.fast)

    def forward(self, features, xyz):
        if features.ndim != 3 or features.shape[-1] != 6 or xyz.shape != features.shape[:2] + (3,):
            raise ValueError("Expected B x N x 6 features and B x N x 3 metric coordinates")
        if features.size(1) < 32:
            raise ValueError("At least 32 points are required")
        coords = xyz.detach().cpu().numpy() if torch.is_tensor(xyz) else xyz
        return torch.stack(
            [self.block(f, np.ascontiguousarray(p, dtype=np.float64)) for f, p in zip(features, coords)]
        )


def log_iou_loss(logits, labels, eps=1e-8):
    keep = labels != -1
    prob = logits.float().softmax(-1) * keep.unsqueeze(-1)
    truth = F.one_hot(labels.clamp_min(0).long(), 2) * keep.unsqueeze(-1)
    intersection = (prob * truth).sum(1)
    union = prob.sum(1) + truth.sum(1) - intersection
    valid = truth.sum(1) > 0
    loss = -(intersection / union.clamp_min(eps)).clamp_min(eps).log()
    block = (loss * valid).sum(1) / valid.sum(1).clamp_min(1)
    return block.sum() / valid.any(1).sum().clamp_min(1)
