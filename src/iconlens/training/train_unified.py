"""Train a descriptor on every unified variant and size, with a separate Lucide pilot."""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from iconlens.core.paths import FEATURES
from iconlens.data.unified_views import catalog, holdout
from iconlens.recognition.icon_features import Encoder, normalize


def sampling(rows, ids):
    groups = defaultdict(lambda: defaultdict(list))
    libs = defaultdict(list)
    for i in ids:
        row = rows[i]
        groups[row["name"]][row["library"]].append(i)
        libs[row["library"]].append(i)
    weights = []
    choices = []
    for i in ids:
        row = rows[i]
        group = groups[row["name"]]
        lib = row["library"]
        weights.append(
            0.5 / (len(groups) * len(group) * len(group[lib]))
            + 0.5 / (len(libs) * len(libs[lib]))
        )
        choices.append([v for k, v in group.items() if k != lib] or [group[lib]])
    return np.array(weights), choices


def neighbors(base, labels):
    result = []
    for i in range(0, len(base), 256):
        sim = base[i : i + 256] @ base.T
        sim.masked_fill_(labels[i : i + 256, None] == labels[None, :], -2)
        result.append(sim.topk(5).indices)
    return torch.cat(result)


@torch.no_grad()
def evaluate(net, views, labels, train, test, ref):
    net.eval()

    def encode(indices, size):
        return torch.cat(
            [net(normalize(views[idx, size, None])) for idx in indices.split(512)]
        )

    gallery = encode(train, ref)
    valid = torch.isin(labels[test], labels[train])
    query = test[valid]
    if not len(query):
        raise ValueError("no shared concepts")
    pred = torch.cat([(z @ gallery.T).argmax(1) for z in encode(query, 2).split(128)])
    score = (labels[train[pred]] == labels[query]).float().mean().item()
    print(
        "pilot 16px to 32px shared",
        len(query),
        "of",
        len(test),
        "top1",
        score,
        flush=True,
    )
    return score


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def train(folder, epochs, batch, pilot, init=FEATURES):
    torch.set_num_threads(3)
    torch.manual_seed(70)
    device = "cuda"
    rows, sizes = catalog(folder)
    x = np.load(folder / "views.npy", mmap_mode="c")
    if x.shape != (len(rows), len(sizes), 32, 32):
        raise ValueError("unexpected view cache")
    views = torch.from_numpy(x).to(device)
    names, y = np.unique([r["name"] for r in rows], return_inverse=True)
    labels = torch.tensor(y, device=device)
    with np.load(folder / "index.npz") as index:
        shapes = index["vectors"]
    mask = holdout(rows, shapes) if pilot else np.zeros(len(rows), bool)
    ids = np.flatnonzero(~mask).tolist()
    active = torch.tensor(ids, device=device)
    test = torch.tensor(np.flatnonzero(mask), device=device)
    weights, choices = sampling(rows, ids)
    ref = sizes.index(32)
    net = Encoder().to(device, memory_format=torch.channels_last)
    net.load_state_dict(
        torch.load(init, map_location="cpu", weights_only=True)["model"]
    )
    print(
        "pilot" if pilot else "full",
        "variants",
        len(ids),
        "sizes",
        sizes,
        "epochs",
        epochs,
        "batch",
        batch,
        flush=True,
    )
    if pilot:
        evaluate(net, views, labels, active, test, ref)
    near = neighbors(torch.from_numpy(shapes[~mask]).to(device), labels[active])
    opt = torch.optim.AdamW(net.parameters(), lr=0.00025, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    state = folder.parent / ("pilot.pt" if pilot else "full.pt")
    losses = []
    if state.exists():
        ck = torch.load(state, map_location="cpu", weights_only=True)
        if ck["config"] != (epochs, batch):
            raise ValueError("resume configuration mismatch")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        schedule.load_state_dict(ck["schedule"])
        scaler.load_state_dict(ck["scaler"])
        losses = ck["losses"]
    for epoch in range(len(losses), epochs):
        net.train()
        rng = np.random.default_rng(70 + epoch)
        rand = random.Random(70 + epoch)
        torch.manual_seed(70 + epoch)
        positive = torch.tensor(
            [rand.choice(rand.choice(group)) for group in choices], device=device
        )
        order = np.concatenate(
            [np.arange(len(ids)), rng.choice(len(ids), len(ids) // 4, p=weights)]
        )
        rng.shuffle(order)
        log = []
        for step, idx in enumerate(torch.tensor(order, device=device).split(batch)):
            hard = near[idx, torch.randint(5, idx.shape, device=device)]
            local = torch.cat([idx, hard])
            anchors = active[local]
            partners = torch.where(
                torch.rand(len(local), device=device) < 0.35, positive[local], anchors
            )
            # Cycling guarantees that every variant contributes every size in 14 epochs.
            first = views[anchors, (anchors + epoch) % len(sizes)]
            second = views[
                partners, torch.randint(len(sizes), local.shape, device=device)
            ]
            data = normalize(torch.cat([first, second])[:, None])
            data = data.pow(0.8 + 0.45 * torch.rand(len(data), 1, 1, 1, device=device))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                u, v = net(data.contiguous(memory_format=torch.channels_last)).chunk(2)
            cls = labels[anchors]
            ignore = cls[:, None] == cls[None, :]
            ignore.fill_diagonal_(False)
            logits = (u @ v.T / 0.045).masked_fill(ignore, -1e5)
            target = torch.arange(len(u), device=device)
            loss = (
                F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
            ) / 2
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            log.append(loss.detach())
            if step % 100 == 0:
                print(
                    "epoch",
                    epoch + 1,
                    "step",
                    step,
                    "loss",
                    loss.item(),
                    "peak MiB",
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
        if not opt.state:
            raise RuntimeError("AMP skipped all optimizer updates")
        schedule.step()
        losses.append(torch.stack(log).mean().item())
        if not np.isfinite(losses[-1]):
            raise ValueError("nonfinite loss")
        save(
            state,
            {
                "model": net.state_dict(),
                "opt": opt.state_dict(),
                "schedule": schedule.state_dict(),
                "scaler": scaler.state_dict(),
                "losses": losses,
                "config": (epochs, batch),
            },
        )
        print("epoch", epoch + 1, "mean", losses[-1], flush=True)
    if pilot:
        evaluate(net, views, labels, active, test, ref)
        return
    net.eval()
    with torch.no_grad():
        features = torch.cat(
            [
                net(normalize(chunk[:, None])).half().cpu()
                for chunk in views.flatten(0, 1).split(512)
            ]
        )
    save(
        folder / "icon-features.pt",
        {
            "model": net.cpu().state_dict(),
            "features": features,
            "labels": labels.cpu().repeat_interleave(len(sizes)),
            "names": names.tolist(),
            "losses": losses,
            "reviewed": 0,
        },
    )
    print("indexed", features.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--init", type=Path, default=FEATURES)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if args.epochs < 14 and not args.pilot:
        p.error("full coverage requires at least 14 epochs")
    train(args.folder, args.epochs, args.batch, args.pilot, args.init)
