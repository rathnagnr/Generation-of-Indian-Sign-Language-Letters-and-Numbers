"""
Loads a trained checkpoint and turns text into sign images.

    python inference.py                                  asks for text until you press Enter on an empty line
    python inference.py "welcome to class"               one sentence
    python inference.py --checkpoint isl_weights.pt      a particular file
"""
import argparse
import os
import re
import sys

import torch
from PIL import Image, ImageDraw, ImageFont

import checkpoints
from model import Z_DIM, Generator, load_weights

HERE = os.path.dirname(os.path.abspath(__file__))


def text_to_tokens(text, classes):
    """List of class indices, with None for each space or punctuation mark."""
    index = {name.lower(): i for i, name in enumerate(classes)}
    tokens, skipped = [], set()
    for part in re.findall(r"[a-z0-9]+|[^a-z0-9]+", text.strip().lower()):
        if not part[0].isalnum():
            tokens.append(None)
        elif part in index:
            tokens.append(index[part])
        else:
            tokens.extend(index[c] for c in part if c in index)
            skipped.update(c for c in part if c not in index)
    if skipped:
        print("No sign for:", " ".join(sorted(skipped)))
    return tokens


def load_generator(path, device="cuda"):
    state = checkpoints.load(path, "cpu")          # only the generator needs to go to the GPU
    gen = Generator(len(state["classes"])).to(device).eval()
    load_weights(gen, state["gen_ema"], state["size"])
    return gen, state


@torch.no_grad()
def render(gen, state, tokens, per_row=8, seed=None):
    size, classes, device = state["size"], state["classes"], next(gen.parameters()).device
    tile = max(size, 128)                          # small images are enlarged so labels fit
    rows = (len(tokens) + per_row - 1) // per_row
    sheet = Image.new("RGB", (per_row * (tile + 2), rows * (tile + 2)))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(os.path.join(HERE, "AurulentSansMono-Regular.otf"), 16)
    rng = torch.Generator(device)
    rng.manual_seed(seed) if seed is not None else rng.seed()
    for position, token in enumerate(tokens):
        if token is None:
            continue                               # a black tile
        z = torch.randn(1, Z_DIM, device=device, generator=rng)
        image = gen(z, torch.tensor([token], device=device), size, state["alpha"])[0]
        array = ((image * 0.5 + 0.5) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        x, y = position % per_row * (tile + 2), position // per_row * (tile + 2)
        sheet.paste(Image.fromarray(array).resize((tile, tile), Image.BICUBIC), (x, y))
        draw.text((x + 3, y + 2), classes[token].lower(), fill=(0, 0, 255), font=font)
    return sheet


def export(state, path):
    """Saves only what inference needs: much smaller than a training checkpoint, easy to share."""
    torch.save({key: state[key] for key in ("size", "alpha", "classes", "gen_ema")}, path)
    print(f"Saved weights to {path} ({os.path.getsize(path) / 1e6:.0f} MB)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="?", help="asked for if omitted")
    p.add_argument("--checkpoint", help="file to load (default: newest in --run)")
    p.add_argument("--run", default="runs/default", help="training output folder")
    p.add_argument("--size", type=int, help="use the checkpoint of this resolution in --run")
    p.add_argument("--output", default="signs.png")
    p.add_argument("--per-row", type=int, default=8)
    p.add_argument("--seed", type=int)
    p.add_argument("--export", metavar="FILE", help="save the inference weights to FILE and exit")
    args = p.parse_args()
    if not torch.cuda.is_available():
        sys.exit("A CUDA GPU is required.")
    path = args.checkpoint or checkpoints.latest(args.run, args.size)
    if not path or not os.path.isfile(path):
        sys.exit(f"No checkpoint found at {args.checkpoint or args.run}. Use --checkpoint or --run.")
    print(f"Loading {path}")
    gen, state = load_generator(path)
    if args.export:
        export(state, args.export)
        return

    def generate(text):
        tokens = text_to_tokens(text, state["classes"])
        if not any(t is not None for t in tokens):
            print("Nothing to generate")
            return
        render(gen, state, tokens, args.per_row, args.seed).save(args.output)
        print(f"Saved {args.output}")

    if args.text:
        generate(args.text)
        return
    print("Signs available:", " ".join(state["classes"]))
    while True:
        try:
            text = input("Text (empty to quit): ")
        except (EOFError, KeyboardInterrupt):
            break
        if not text.strip():
            break
        generate(text)


if __name__ == "__main__":
    main()
