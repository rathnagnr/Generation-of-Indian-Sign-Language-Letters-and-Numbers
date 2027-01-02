"""Inception Score and Frechet Inception Distance, using torchvision's ImageNet InceptionV3."""
import argparse
import sys

import torch
import torch.nn.functional as F
from torchvision.models import inception_v3, Inception_V3_Weights

import checkpoints
from data import load_dataset
from inference import load_generator
from model import Z_DIM


@torch.no_grad()
def features(net, images):
    """images in [-1, 1] -> (2048-d pooled features, class probabilities)"""
    x = F.interpolate(images, size=299, mode="bilinear", align_corners=False)
    mean = x.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    pooled = {}
    hook = net.avgpool.register_forward_hook(lambda m, i, o: pooled.update(f=o.flatten(1)))
    logits = net((x * 0.5 + 0.5 - mean) / std)
    hook.remove()
    return pooled["f"].double(), logits.softmax(1).double()


def frechet(a, b):
    mean_a, mean_b, cov_a, cov_b = a.mean(0), b.mean(0), torch.cov(a.T), torch.cov(b.T)
    values, vectors = torch.linalg.eigh(cov_a)
    root_a = vectors * values.clamp(min=0).sqrt() @ vectors.T
    trace_root = torch.linalg.eigvalsh(root_a @ cov_b @ root_a).clamp(min=0).sqrt().sum()
    return ((mean_a - mean_b).pow(2).sum() + cov_a.trace() + cov_b.trace() - 2 * trace_root).item()


def inception_score(probs, splits=10):
    scores = []
    for part in probs.chunk(splits):
        kl = part * (part.clamp(min=1e-12).log() - part.mean(0).clamp(min=1e-12).log())
        scores.append(kl.sum(1).mean().exp().item())
    return sum(scores) / len(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/default")
    p.add_argument("--size", type=int)
    p.add_argument("--data", default="data")
    p.add_argument("--count", type=int, default=10000, help="number of real and generated images")
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    path = checkpoints.latest(args.run, args.size)
    if not path:
        sys.exit(f"No checkpoint found in {args.run}")
    torch.manual_seed(0)
    gen, state = load_generator(path)
    size = state["size"]
    images, labels, classes = load_dataset(args.data, size, workers=16)
    if classes != state["classes"]:
        sys.exit("The dataset's classes differ from the checkpoint's")
    net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1).cuda().eval()
    chosen = torch.randperm(len(images))[:args.count]
    real, fake, probs = [], [], []
    for part in chosen.split(args.batch):
        real.append(features(net, torch.from_numpy(images[part.numpy()]).cuda().float() / 127.5 - 1)[0])
        y = torch.from_numpy(labels[part.numpy()]).cuda()
        with torch.no_grad():
            generated = gen(torch.randn(len(part), Z_DIM, device="cuda"), y, size, state["alpha"])
        f, q = features(net, generated)
        fake.append(f)
        probs.append(q)
    print(f"{path}: {len(chosen)} images")
    print(f"FID {frechet(torch.cat(real), torch.cat(fake)):.2f}")
    print(f"IS  {inception_score(torch.cat(probs)):.3f}")


if __name__ == "__main__":
    main()
