"""Generator and critic of the attention-based progressive GAN (arXiv:2508.09522)."""
import torch
import torch.nn.functional as F
from torch import nn

Z_DIM = 512
START_SIZE = 8
MAX_SIZE = 1024
LABEL_MAP_SIZE = 512                      # the critic maps a label to a 512x512 plane
CHANNELS = {8: 512, 16: 512, 32: 512, 64: 256, 128: 128, 256: 64, 512: 32, 1024: 16}
ATTENTION_SIZES = (64, 128)
ATTENTION_KEY_SIZE = 32                   # keys/values are pooled to 32x32 to fit in memory


def load_weights(module, state, trained_size):
    """Loads a checkpoint that may predate the layers above the resolution it had reached."""
    missing, unexpected = module.load_state_dict(state, strict=False)
    wrong = [k for k in missing if not is_above(k, trained_size)]
    if wrong or unexpected:
        raise RuntimeError(f"Checkpoint does not match the model: missing {wrong}, unexpected {unexpected}")


def is_above(name, size):
    """True if a parameter belongs to a resolution higher than `size`, e.g. blocks.1024.conv1.weight."""
    return any(part.isdigit() and int(part) > size for part in name.split("."))


def sizes_up_to(size):
    """[8, 16, ..., size]"""
    return [s for s in CHANNELS if s <= size]


class WSConv2d(nn.Module):
    """Weight-standardised convolution (Eq. 2), rescaled so activations keep unit variance."""

    def __init__(self, in_ch, out_ch, kernel=3, padding=1, gain=2 ** 0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, kernel, kernel))
        self.bias = nn.Parameter(torch.zeros(out_ch))
        self.padding = padding
        self.scale = gain / (in_ch * kernel * kernel) ** 0.5

    def forward(self, x):
        var, mean = torch.var_mean(self.weight, dim=(1, 2, 3), keepdim=True, unbiased=False)
        weight = (self.weight - mean) * torch.rsqrt(var + 1e-8) * self.scale
        return F.conv2d(x, weight, self.bias, padding=self.padding)


class EqualConv2d(nn.Module):
    """Plain convolution with run-time weight scaling, for toRGB and fromRGB."""

    def __init__(self, in_ch, out_ch, gain):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, 1, 1))
        self.bias = nn.Parameter(torch.zeros(out_ch))
        self.scale = gain / in_ch ** 0.5

    def forward(self, x):
        return F.conv2d(x, self.weight * self.scale, self.bias)


def pixel_norm(x):                        # Eq. 3
    return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-8)


class SelfAttention(nn.Module):
    """SAGAN self-attention. gamma starts at 0, so the layer starts as the identity."""

    def __init__(self, channels, size):
        super().__init__()
        self.query = nn.Conv2d(channels, channels // 8, 1)
        self.key = nn.Conv2d(channels, channels // 8, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.pool = size // ATTENTION_KEY_SIZE

    def forward(self, x):
        q = self.query(x).flatten(2).transpose(1, 2)              # B, N, C'
        k = F.max_pool2d(self.key(x), self.pool).flatten(2)       # B, C', M
        v = F.max_pool2d(self.value(x), self.pool).flatten(2)     # B, C, M
        attention = torch.softmax(q @ k, dim=-1)                  # B, N, M
        return x + self.gamma * (v @ attention.transpose(1, 2)).view_as(x)


def attention_or_identity(channels, size):
    return SelfAttention(channels, size) if size in ATTENTION_SIZES else nn.Identity()


class GeneratorBlock(nn.Module):
    """conv -> (attention) -> conv, each conv followed by LeakyReLU and pixel norm."""

    def __init__(self, in_ch, out_ch, size):
        super().__init__()
        self.conv1 = WSConv2d(in_ch, out_ch)
        self.attention = attention_or_identity(out_ch, size)
        self.conv2 = WSConv2d(out_ch, out_ch)

    def forward(self, x):
        x = pixel_norm(F.leaky_relu(self.conv1(x), 0.2))
        x = self.attention(x)
        return pixel_norm(F.leaky_relu(self.conv2(x), 0.2))


class Generator(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(num_classes, num_classes)
        first = CHANNELS[START_SIZE]
        # (noise + label) x 1x1  ->  first x 8x8
        self.input_weight = nn.Parameter(torch.randn(Z_DIM + num_classes, first, START_SIZE, START_SIZE))
        self.input_bias = nn.Parameter(torch.zeros(first))
        self.input_scale = (2 / (Z_DIM + num_classes)) ** 0.5 / 4
        self.first = GeneratorBlock(first, first, START_SIZE)
        self.blocks = nn.ModuleDict({str(s): GeneratorBlock(CHANNELS[s // 2], CHANNELS[s], s)
                                     for s in CHANNELS if s > START_SIZE})
        self.to_rgb = nn.ModuleDict({str(s): EqualConv2d(CHANNELS[s], 3, gain=1) for s in CHANNELS})

    def forward(self, z, labels, size, alpha=1.0):
        x = pixel_norm(torch.cat([z, self.embedding(labels)], dim=1))[:, :, None, None]
        x = F.conv_transpose2d(x, self.input_weight * self.input_scale, self.input_bias)
        x = self.first(pixel_norm(F.leaky_relu(x, 0.2)))
        previous = None
        for s in sizes_up_to(size)[1:]:
            previous = F.interpolate(x, scale_factor=2, mode="nearest")
            x = self.blocks[str(s)](previous)
        rgb = self.to_rgb[str(size)](x)
        if previous is not None and alpha < 1:                    # Eq. 4
            rgb = (1 - alpha) * self.to_rgb[str(size // 2)](previous) + alpha * rgb
        return torch.tanh(rgb)


class CriticBlock(nn.Module):
    """conv -> (attention) -> conv -> halve the resolution."""

    def __init__(self, in_ch, out_ch, size):
        super().__init__()
        self.conv1 = WSConv2d(in_ch, in_ch)
        self.attention = attention_or_identity(in_ch, size)
        self.conv2 = WSConv2d(in_ch, out_ch)

    def forward(self, x):
        x = self.attention(F.leaky_relu(self.conv1(x), 0.2))
        return F.avg_pool2d(F.leaky_relu(self.conv2(x), 0.2), 2)


class Critic(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(num_classes, num_classes)
        self.label_map = nn.Linear(num_classes, LABEL_MAP_SIZE ** 2)
        self.from_rgb = nn.ModuleDict({str(s): EqualConv2d(4, CHANNELS[s], gain=2 ** 0.5) for s in CHANNELS})
        self.blocks = nn.ModuleDict({str(s): CriticBlock(CHANNELS[s], CHANNELS[s // 2], s)
                                     for s in CHANNELS if s > START_SIZE})
        last = CHANNELS[START_SIZE]
        self.conv = WSConv2d(last + 1, last)
        self.conv_full = WSConv2d(last, last, kernel=START_SIZE, padding=0)
        self.out = nn.Linear(last, 1)

    def forward(self, images, labels, alpha=1.0):
        size = images.shape[-1]
        plane = self.label_map(self.embedding(labels)).view(-1, 1, LABEL_MAP_SIZE, LABEL_MAP_SIZE)
        # The same plane at every resolution, so fade-in never changes what the label looks like
        x = torch.cat([images, F.adaptive_avg_pool2d(plane, size)], dim=1)
        h = F.leaky_relu(self.from_rgb[str(size)](x), 0.2)
        if size > START_SIZE:
            h = self.blocks[str(size)](h)
            if alpha < 1:
                low = F.leaky_relu(self.from_rgb[str(size // 2)](F.avg_pool2d(x, 2)), 0.2)
                h = (1 - alpha) * low + alpha * h
            for s in reversed(sizes_up_to(size // 2)[1:]):
                h = self.blocks[str(s)](h)
        # Minibatch standard deviation; the epsilon keeps its gradient finite for identical samples
        std = torch.sqrt(h.var(dim=0, unbiased=False) + 1e-8).mean()
        h = torch.cat([h, std.expand(h.shape[0], 1, *h.shape[2:])], dim=1)
        h = F.leaky_relu(self.conv(h), 0.2)
        h = F.leaky_relu(self.conv_full(h), 0.2)
        return self.out(h.flatten(1))
