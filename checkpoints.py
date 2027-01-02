"""One file per epoch. Keeps the newest few and the last one of every resolution."""
import os
import re

import torch

_NAME = re.compile(r"^size(\d+)_epoch(\d+)\.pt$")


def path_for(directory, size, epoch):
    return os.path.join(directory, f"size{size}_epoch{epoch}.pt")


def find(directory):
    """Sorted list of (size, epoch)."""
    if not os.path.isdir(directory):
        return []
    return sorted((int(m[1]), int(m[2])) for m in map(_NAME.match, os.listdir(directory)) if m)


def latest(directory, size=None):
    found = [key for key in find(directory) if size is None or key[0] == size]
    return path_for(directory, *found[-1]) if found else None


def save(directory, size, epoch, state, keep):
    path = path_for(directory, size, epoch)
    torch.save(state, path + ".tmp")              # an interrupted save is never picked up
    os.replace(path + ".tmp", path)
    found = find(directory)
    last_of_size = dict(found)                    # sorted, so the last epoch wins
    for s, e in found[:-keep]:
        if last_of_size[s] != e:
            os.remove(path_for(directory, s, e))


def load(path, device):
    return torch.load(path, map_location=device, weights_only=True)
