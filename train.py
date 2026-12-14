import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dthnet import DTHNet, log_iou_loss
from dthnet.data import TrainSet, load, split_files

BASE_LR = 3e-4
WARMUP_EPOCHS = 3
DECAY_EPOCHS = 20
MAX_GRAD_NORM = 1.0


def learning_rate(epoch):
    if epoch < 1:
        raise ValueError("Epoch numbers start at 1")
    warmup = min(epoch / WARMUP_EPOCHS, 1.0)
    return BASE_LR * warmup * 0.5 ** ((epoch - 1) // DECAY_EPOCHS)


@torch.inference_mode()
def validate(net, files):
    net.eval()
    device = next(net.parameters()).device
    cm = np.zeros((2, 2), dtype=np.int64)
    for path in files:
        data = load(path)
        x = torch.from_numpy(data["features"]).to(device)
        scores = net(x[None], data["xyz"][None])[0]
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite validation scores")
        pred = scores.argmax(-1).cpu().numpy()
        y = data["semantic"]
        keep = y >= 0
        cm += np.bincount(2 * y[keep] + pred[keep], minlength=4).reshape(2, 2)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    scores = [float(a / b) if b else None for a, b in zip(tp, union)]
    valid = [v for v in scores if v is not None]
    return {
        "Head_IoU": scores[1],
        "Outer_IoU": scores[0],
        "mIoU": float(np.mean(valid)) if valid else None,
    }


def train_epoch(net, loader, opt, device, micro):
    net.train()
    total, count = 0.0, 0
    for f, xyz, y in loader:
        opt.zero_grad(set_to_none=True)
        for i in range(0, len(f), micro):
            s = slice(i, i + micro)
            scores = net(f[s].to(device), xyz[s])
            loss = log_iou_loss(scores, y[s].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            (loss * (len(f[s]) / len(f))).backward()
            total += loss.detach().item() * len(f[s])
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), max_norm=MAX_GRAD_NORM, norm_type=2.0, error_if_nonfinite=True
        )
        opt.step()
        count += len(f)
    return total / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/dthnet"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--points", type=int, default=24000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int, default=1)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--recurrent-divisor", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path)
    p.add_argument("--no-recompute", action="store_true")
    args = p.parse_args()
    if min(args.micro, args.batch, args.epochs) <= 0 or args.points < 32:
        p.error("Invalid batch, micro, epochs or points")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    dataset = TrainSet(args.root, args.points)
    validation = split_files(args.root, "val")
    loader = DataLoader(dataset, args.batch, shuffle=True, num_workers=args.workers)
    config = dict(k=args.k, heads=args.heads)
    if args.recurrent_divisor != 1:
        config["recurrent_divisor"] = args.recurrent_divisor
    net = DTHNet(**config, chunk=args.chunk, recompute=not args.no_recompute).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=BASE_LR, weight_decay=1e-4)
    start, best = 0, -1.0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Checkpoint configuration mismatch")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start, best = saved["epoch"], saved["best"]
        del saved
    for epoch in range(start + 1, args.epochs + 1):
        np.random.seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        lr = learning_rate(epoch)
        for group in opt.param_groups:
            group["lr"] = lr
        loss = train_epoch(net, loader, opt, args.device, args.micro)
        val = validate(net, validation)
        if val["mIoU"] is None:
            raise ValueError("Empty validation labels")
        stats = dict(epoch=epoch, lr=lr, loss=loss, **val)
        print(json.dumps(stats), flush=True)
        with (args.out / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(stats) + "\n")
        state = dict(epoch=epoch, config=config, model=net.state_dict())
        if val["mIoU"] > best:
            best = val["mIoU"]
            torch.save(state, args.out / "best.pt")
        torch.save(
            dict(**state, optimizer=opt.state_dict(), best=best),
            args.out / "last.pt",
        )


if __name__ == "__main__":
    main()
