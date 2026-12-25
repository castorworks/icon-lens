"""Adapt the final embedding projection from labeled crops and stored references."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from iconlens.core.paths import INDEX
from iconlens.recognition.icon_features import Encoder, normalize
from iconlens.training.train_features import reviewed


@torch.no_grad()
def fold_projection(net, transform):
    """Fold a linear transform after the encoder's frozen eval-mode Linear + BN."""
    linear, bn = net.body[-2:]
    scale = bn.weight / (bn.running_var + bn.eps).sqrt()
    bias = bn.bias - scale * bn.running_mean
    linear.weight.copy_(transform @ (scale[:, None] * linear.weight))
    bn.running_mean.zero_()
    bn.running_var.fill_(1)
    bn.weight.fill_((1 + bn.eps) ** 0.5)
    bn.bias.copy_(transform @ bias)


@torch.no_grad()
def mine(queries, targets, refs, labels):
    # Use the nearest positive across styles, plus high-scoring other names.
    pairs = []
    for q, t in zip(queries.split(16), targets.split(16), strict=True):
        sim = q @ refs.T
        same = t[:, None] == labels[None, :]
        if not same.any(1).all() or (~same).sum(1).min() < 5:
            raise ValueError("Missing positive or negative references")
        pos = sim.masked_fill(~same, -torch.inf).argmax(1, keepdim=True)
        neg = sim.masked_fill_(same, -torch.inf).topk(5).indices
        pairs.append(torch.cat([pos, neg], 1))
    return torch.cat(pairs)


def fit(queries, targets, refs, labels, epochs):
    pairs = mine(queries, targets, refs, labels)
    identity = torch.eye(refs.shape[1], device=refs.device)
    transform = identity.clone().requires_grad_()
    optimizer = torch.optim.Adam([transform], lr=0.0003)
    losses = []
    for epoch in range(epochs):
        values = []
        for idx in torch.randperm(len(queries), device=refs.device).split(64):
            q = F.normalize(F.linear(queries[idx], transform), dim=-1)
            bank = F.normalize(F.linear(refs[pairs[idx]], transform), dim=-1)
            scores = (q[:, None] * bank).sum(-1) / 0.045
            # Keep the metric close to the original for names absent from this batch.
            loss = (
                F.cross_entropy(scores, torch.zeros_like(targets[idx]))
                + 0.02 * (transform - identity).square().sum()
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite projection loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            values.append(loss.detach())
        losses.append(torch.stack(values).mean().item())
        print("epoch", epoch + 1, "loss", losses[-1], flush=True)
    return transform.detach(), losses


def adapt(init, folder, output, epochs, device):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    data = torch.load(init, map_location="cpu", weights_only=True)
    with np.load(INDEX) as index:
        if np.unique(index["names"]).tolist() != data["names"]:
            raise ValueError(
                "The training checkpoint and shape index use different labels"
            )
    examples = list(reviewed(folder, data["names"]))
    if not examples:
        raise ValueError("No usable named crops in the training split")
    net = Encoder().to(device).eval()
    net.load_state_dict(data["model"])
    images = torch.from_numpy(np.stack([x for x, _ in examples]))
    targets = torch.tensor([y for _, y in examples], device=device)
    # Each job has a complete snapshot. Replace previous user rows, not the library.
    count = len(data["labels"]) - data.get("reviewed", 0)
    if not 0 < count <= len(data["features"]) or len(data["features"]) != len(
        data["labels"]
    ):
        raise ValueError("Invalid reference count")
    refs = data["features"][:count].to(device, dtype=torch.float32)
    labels = data["labels"][:count].to(device)
    with torch.no_grad():
        queries = torch.cat(
            [net(normalize(chunk[:, None].to(device))) for chunk in images.split(256)]
        )
    transform, losses = fit(queries, targets, refs, labels, epochs)
    fold_projection(net, transform)

    # L2 normalization cancels the unknown pre-normalization length of stored rows.
    def project(x):
        return F.normalize(F.linear(x, transform), dim=1).half().cpu()

    vectors = [project(chunk) for chunk in refs.split(8192)]
    vectors.append(project(queries))
    data.update(
        model=net.cpu().state_dict(),
        features=torch.cat(vectors),
        labels=torch.cat([labels.cpu(), targets.cpu()]),
        losses=losses,
        reviewed=len(examples),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(output)
    print("library", count, "reviewed", len(examples), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--reviewed", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.epochs < 1 or args.init.resolve() == args.output.resolve():
        p.error("Use positive epochs and a separate output checkpoint")
    adapt(args.init, args.reviewed, args.output, args.epochs, args.device)
