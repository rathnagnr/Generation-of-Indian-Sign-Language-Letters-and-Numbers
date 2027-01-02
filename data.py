"""Resizes the dataset once at start-up into one array, so training never decodes large JPEGs."""
import os
from multiprocessing import Pool

import numpy as np
from PIL import Image

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def list_images(data_dir):
    classes = sorted(d.name for d in os.scandir(data_dir) if d.is_dir())
    files = [(os.path.join(data_dir, c, f), index)
             for index, c in enumerate(classes)
             for f in sorted(os.listdir(os.path.join(data_dir, c))) if f.lower().endswith(EXTENSIONS)]
    if not files:
        raise SystemExit(f"No images found in class folders under {data_dir}")
    return classes, files


def _load(job):
    path, size = job
    image = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR, reducing_gap=3.0)
    return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)


def load_dataset(data_dir, size, workers):
    """
    Returns (images as a uint8 array N x 3 x size x size, labels, class names).
    The images stay in RAM: 42k of them take about 2 GB at 128x128 33 GB at 512x512 and 132 GB at 1024x1024.
    """
    classes, files = list_images(data_dir)
    print(f"Loading {len(files)} images at {size}x{size} into RAM ({len(files) * 3 * size * size / 1e9:.1f} GB)")
    images = np.empty((len(files), 3, size, size), dtype=np.uint8)
    with Pool(workers) as pool:
        for i, array in enumerate(pool.imap(_load, [(p, size) for p, _ in files], chunksize=8)):
            images[i] = array
    labels = np.array([label for _, label in files], dtype=np.int64)
    return images, labels, classes
