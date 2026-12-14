import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dthnet import DTHNet
from dthnet.data import load


def restore(path, device, chunk=1024):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = DTHNet(**state["config"], chunk=chunk)
    net.load_state_dict(state["model"])
    return net.to(device).eval()


@torch.inference_mode()
def predict(net, data):
    xyz = data["xyz"]
    x = torch.from_numpy(data["features"]).to(next(net.parameters()).device)
    logits = net(x[None], xyz[None])[0]
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite prediction")
    return logits.argmax(1).cpu().numpy(), logits.softmax(-1)[:, 1].cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("block", type=Path)
    p.add_argument("--out", type=Path, default=Path("predictions"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--eps-factor", type=float, default=3.0)
    p.add_argument("--semantic-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    net = restore(args.checkpoint, args.device, args.chunk)
    data = load(args.block)
    labels, probability = predict(net, data)
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(
        xyz=data["xyz"], features=data["features"], semantic=labels, head_probability=probability
    )
    if not args.semantic_only:
        from dthnet.instances import cluster, volumes

        ids, eps = cluster(data["xyz"], labels, args.eps_factor)
        result["instance"] = ids
        summary = dict(epsilon_m=eps, volumes_m3=volumes(data["xyz"], ids))
        (args.out / (args.block.stem + ".json")).write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    np.savez_compressed(args.out / (args.block.stem + "_pred.npz"), **result)


if __name__ == "__main__":
    main()
