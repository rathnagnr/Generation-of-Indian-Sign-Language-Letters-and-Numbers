"""Progressive WGAN-GP training. Run again with the same --out to resume."""
import argparse
import copy
import csv
import math
import os
import sys

import torch
from torchvision.utils import save_image
from tqdm import tqdm

import checkpoints
from data import load_dataset
from model import Z_DIM, START_SIZE, MAX_SIZE, Generator, Critic, sizes_up_to, load_weights, is_above

DEVICE = "cuda"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data", help="one sub-folder of images per class")
    p.add_argument("--out", default="runs/default", help="checkpoints, samples and log")
    p.add_argument("--max-size", type=int, default=1024, choices=sizes_up_to(MAX_SIZE))
    # One value per resolution: 8, 16, 32, 64, 128, 256, 512, 1024
    p.add_argument("--epochs", type=int, nargs="+", default=[10, 20, 20, 40, 40, 30, 20, 15])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 32, 32, 32, 16, 16, 8, 4])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda-gp", type=float, default=10.0)
    p.add_argument("--drift", type=float, default=1e-3, help="keeps critic scores near zero")
    p.add_argument("--ema", type=float, default=0.999, help="generator weight averaging")
    p.add_argument("--fade-fraction", type=float, default=0.5, help="share of a stage spent fading in")
    p.add_argument("--keep", type=int, default=3, help="newest checkpoints to keep")
    p.add_argument("--workers", type=int, default=min(18, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def gradient_penalty(critic, real, fake, labels, alpha):
    mix = torch.rand(real.shape[0], 1, 1, 1, device=real.device)
    points = (mix * real + (1 - mix) * fake).requires_grad_(True)
    gradient, = torch.autograd.grad(critic(points, labels, alpha).sum(), points, create_graph=True)
    return ((gradient.flatten(1).norm(2, dim=1) - 1) ** 2).mean()


def load_optimizer(optimizer, module, state):
    """
    Adam state is stored by parameter position. A checkpoint saved before a resolution was added
    to the model has fewer positions, so match them up by parameter name.
    """
    names = [name for name, _ in module.named_parameters()]
    count = len(state["param_groups"][0]["params"])
    if count < len(names):
        # Drop the highest resolutions until the parameter count matches the checkpoint
        for size in reversed(sizes_up_to(MAX_SIZE)):
            old = [i for i, name in enumerate(names) if not is_above(name, size)]
            if len(old) == count:
                break
        else:
            sys.exit("The optimizer state in the checkpoint does not match the model")
        group = dict(state["param_groups"][0], params=list(range(len(names))))
        state = {"state": {old[i]: value for i, value in state["state"].items()}, "param_groups": [group]}
    optimizer.load_state_dict(state)


def train_step(gen, critic, gen_ema, opt_g, opt_d, real, labels, size, alpha, args):
    """One critic update and one generator update. Returns statistics."""
    z = torch.randn(real.shape[0], Z_DIM, device=DEVICE)
    fake = gen(z, labels, size, alpha)            # same labels as the real batch

    real_score = critic(real, labels, alpha)
    fake_score = critic(fake.detach(), labels, alpha)
    gp = gradient_penalty(critic, real, fake.detach(), labels, alpha)
    loss_d = (fake_score.mean() - real_score.mean() + args.lambda_gp * gp
              + args.drift * real_score.pow(2).mean())                         # Eq. 5
    opt_d.zero_grad(set_to_none=True)
    loss_d.backward()
    opt_d.step()

    critic.requires_grad_(False)
    loss_g = -critic(fake, labels, alpha).mean()                               # Eq. 6
    opt_g.zero_grad(set_to_none=True)
    loss_g.backward()
    opt_g.step()
    critic.requires_grad_(True)

    with torch.no_grad():
        torch._foreach_lerp_(list(gen_ema.parameters()), list(gen.parameters()), 1 - args.ema)
    return torch.stack([real_score.mean() - fake_score.mean(), gp, loss_d, loss_g]).detach()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("A CUDA GPU is required.")
    sizes = sizes_up_to(args.max_size)
    if min(len(args.epochs), len(args.batch_sizes)) < len(sizes):
        sys.exit(f"--epochs and --batch-sizes need {len(sizes)} values (one per resolution)")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    images, targets, classes = load_dataset(args.data, args.max_size, args.workers)
    images, targets = torch.from_numpy(images), torch.from_numpy(targets)
    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)

    gen = Generator(len(classes)).to(DEVICE)
    critic = Critic(len(classes)).to(DEVICE)
    gen_ema = copy.deepcopy(gen).requires_grad_(False)
    opt_g = torch.optim.Adam(gen.parameters(), args.lr, betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(critic.parameters(), args.lr, betas=(0.0, 0.99))

    # Resume from the newest checkpoint
    stage, first_epoch = 0, 0
    path = checkpoints.latest(args.out)
    if path:
        state = checkpoints.load(path, DEVICE)
        if state["classes"] != classes:
            sys.exit(f"{path} was trained on different classes; use another --out")
        for name, module in [("gen", gen), ("critic", critic), ("gen_ema", gen_ema)]:
            load_weights(module, state[name], state["size"])
        load_optimizer(opt_g, gen, state["opt_g"])
        load_optimizer(opt_d, critic, state["opt_d"])
        stage, first_epoch = int(math.log2(state["size"] / START_SIZE)), state["epoch"]
        if first_epoch >= args.epochs[stage]:
            stage, first_epoch = stage + 1, 0
        print(f"Resumed from {path}")

    # Fixed inputs, so sample grids can be compared between epochs
    sample_labels = torch.arange(len(classes), device=DEVICE)
    sample_z = torch.randn(len(classes), Z_DIM, device=DEVICE,
                           generator=torch.Generator(DEVICE).manual_seed(args.seed))

    log_path = os.path.join(args.out, "log.csv")
    new_log = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as log_file:
        log = csv.writer(log_file)
        if new_log:
            log.writerow(["size", "epoch", "alpha", "real_minus_fake", "gp", "loss_d", "loss_g"])

        for stage in range(stage, len(sizes)):
            size, epochs, batch = sizes[stage], args.epochs[stage], args.batch_sizes[stage]
            shrink = args.max_size // size
            steps = len(images) // batch          # incomplete last batch is dropped
            fade_steps = max(1, args.fade_fraction * epochs * steps)
            for epoch in range(first_epoch, epochs):
                order = torch.randperm(len(images))
                total, alpha = 0, 1.0
                bar = tqdm(range(steps), desc=f"{size}x{size} epoch {epoch + 1}/{epochs}", mininterval=5)
                for i in bar:
                    index = order[i * batch:(i + 1) * batch]
                    real = images[index].to(DEVICE).float() / 127.5 - 1
                    if shrink > 1:
                        real = torch.nn.functional.avg_pool2d(real, shrink)
                    alpha = 1.0 if stage == 0 else min(1.0, (epoch * steps + i + 1) / fade_steps)
                    stats = train_step(gen, critic, gen_ema, opt_g, opt_d,
                                       real, targets[index].to(DEVICE), size, alpha, args)
                    total = total + stats
                    if i % 100 == 0 or i == steps - 1:
                        gap, gp, loss_d, loss_g = stats.tolist()
                        if not all(map(math.isfinite, (gap, gp, loss_d, loss_g))):
                            sys.exit(f"Training diverged at {size}x{size}, epoch {epoch + 1}. Nothing was saved for it.")
                        bar.set_postfix(real_fake=f"{gap:.2f}", gp=f"{gp:.3f}", alpha=f"{alpha:.2f}")

                if not all(torch.isfinite(p).all() for m in (gen, critic) for p in m.parameters()):
                    sys.exit("The weights contain NaN or infinity. Nothing was saved for this epoch.")
                log.writerow([size, epoch + 1, round(alpha, 3)] + [round(v, 4) for v in (total / steps).tolist()])
                log_file.flush()
                checkpoints.save(args.out, size, epoch + 1, {
                    "size": size, "epoch": epoch + 1, "alpha": alpha, "classes": classes,
                    "gen": gen.state_dict(), "critic": critic.state_dict(), "gen_ema": gen_ema.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict()}, args.keep)
                with torch.no_grad():             # one image per class, at the current fade-in value
                    sample = torch.cat([gen_ema(sample_z[i:i + 4], sample_labels[i:i + 4], size, alpha).cpu()
                                        for i in range(0, len(classes), 4)])
                save_image(sample * 0.5 + 0.5, os.path.join(args.out, "samples", f"size{size}_epoch{epoch + 1}.png"), nrow=8)
            first_epoch = 0
            torch.cuda.empty_cache()
    print("Training complete")


if __name__ == "__main__":
    main()
