"""Paired contrastive training with nearest-neighbour negatives and reviewed crops."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from iconlens.core.paths import INDEX, ROOT
from iconlens.data.feature_data import DATA, TRAIN_SIZES, aligned
from iconlens.data.review_split import training_records
from iconlens.recognition.icon_features import WEIGHTS, Encoder, normalize
from iconlens.recognition.recognize import foreground


def reviewed(folder, names):
    by_name = {name: i for i, name in enumerate(names)}
    for record, data in training_records(folder):
        with Image.open(record.parent / "screen.png") as im:
            for item in data["icons"]:
                if item["name"] not in by_name:
                    continue
                x, y, r, b = item["bbox"]
                l, t = max(0, x - 4), max(0, y - 4)
                try:
                    mask = foreground(
                        im.crop((l, t, min(im.width, r + 4), min(im.height, b + 4)))
                    )
                    yield (
                        aligned(mask.crop((x - l, y - t, r - l, b - t))),
                        by_name[item["name"]],
                    )
                except ValueError:
                    print("Skipped blank crop", record, item)


def train(args):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    device = torch.device(args.device)
    with np.load(DATA / "svg.npz") as data, np.load(INDEX) as index:
        for key in ["names", "styles"]:
            if not np.array_equal(data[key], index[key]):
                raise ValueError("Index and feature data differ")
        names, inverse = np.unique(data["names"], return_inverse=True)
        base = torch.as_tensor(index["vectors"], device=device)
        labels = torch.as_tensor(inverse, dtype=torch.long, device=device)
        svg = data["x"]
    n = len(svg)
    views = torch.zeros(
        (n, 4 + len(TRAIN_SIZES), 32, 32), device=device, dtype=torch.uint8
    )
    views[:, :4] = torch.from_numpy(svg).to(device)
    counts = torch.full((n,), 4, device=device)
    for style in ["solid", "regular"]:
        for j, size in enumerate(TRAIN_SIZES):
            with np.load(DATA / f"{style}{size}.npz") as data:
                ids = torch.as_tensor(data["ids"], device=device)
                views[ids, 4 + j] = torch.as_tensor(data["x"], device=device)
                counts[ids] += 1
    corrections = list(reviewed(args.reviewed, names))
    if corrections:
        extra = torch.as_tensor(np.stack([x for x, y in corrections]), device=device)
        extra_y = torch.tensor([y for x, y in corrections], device=device)
        anchors = []
        for y in extra_y:
            anchors.append(torch.where(labels == y)[0])
    print("References", n, "reviewed", len(corrections), flush=True)
    # Hard negatives come from the original pixel index, excluding other styles of the same name.
    nearest = []
    for i in range(0, n, 384):
        sim = base[i : i + 384] @ base.T
        sim.masked_fill_(labels[i : i + 384, None] == labels[None, :], -1)
        nearest.append(sim.topk(5).indices)
    nearest = torch.cat(nearest)
    net = Encoder().to(device, memory_format=torch.channels_last)
    if args.init:
        net.load_state_dict(
            torch.load(args.init, map_location="cpu", weights_only=True)["model"]
        )
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.00025 if args.init else 0.002, weight_decay=0.001
    )
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=0.00012
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    losses = []
    for epoch in range(args.epochs):
        net.train()
        log = []
        for idx in torch.randperm(n, device=device).split(192):
            if len(idx) < 2:
                continue
            neighbor = nearest[idx, torch.randint(5, idx.shape, device=device)]
            ids = torch.cat((idx, neighbor))
            labels_batch = labels[ids]
            a = views[ids, 0]
            b = views[
                ids,
                1 + (torch.rand(len(ids), device=device) * (counts[ids] - 1)).long(),
            ]
            if corrections:
                sel = torch.randperm(len(extra))[:32].tolist()
                refs = torch.stack(
                    [anchors[k][(epoch + len(log)) % len(anchors[k])] for k in sel]
                )
                a = torch.cat((a, views[refs, 0]))
                b = torch.cat((b, extra[sel]))
                labels_batch = torch.cat((labels_batch, extra_y[sel]))
            x = normalize(torch.cat((a, b))[:, None])
            x = x.pow(0.8 + torch.rand((len(x), 1, 1, 1), device=device) * 0.45)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                z = net(x.contiguous(memory_format=torch.channels_last))
            u, v = z.chunk(2)
            logits = (u @ v.T) / 0.045
            other = labels_batch[:, None] == labels_batch[None, :]
            other.fill_diagonal_(False)
            logits = logits.masked_fill(other, -1e5)
            target = torch.arange(len(u), device=device)
            loss = (
                F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
            ) / 2
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            log.append(loss.detach())
        lr.step()
        losses.append(float(torch.stack(log).mean()))
        print("epoch", epoch + 1, "loss", losses[-1], flush=True)
    net.eval()
    with torch.no_grad():
        x = views[torch.arange(counts.max(), device=device)[None, :] < counts[:, None]]
        y = labels.repeat_interleave(counts)
        if corrections:
            x = torch.cat((x, extra))
            y = torch.cat((y, extra_y))
        emb = torch.cat(
            [net(normalize(chunk[:, None])).half().cpu() for chunk in x.split(512)]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dest = args.output.with_suffix(".tmp")
    torch.save(
        {
            "model": net.cpu().state_dict(),
            "features": emb,
            "labels": y.cpu(),
            "names": names.tolist(),
            "losses": losses,
            "reviewed": len(corrections),
        },
        dest,
    )
    dest.replace(args.output)
    print(args.output, emb.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--init", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--reviewed", type=Path, default=ROOT / "datasets/reviewed")
    p.add_argument("--output", type=Path, default=WEIGHTS)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("epochs must be positive")
    train(args)
