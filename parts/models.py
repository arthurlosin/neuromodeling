"""Архитектуры с общими настройками из Config."""
from math import gcd

import torch
from torch import nn
from torch.nn import functional as F


def activation(config):
    return {"silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU,
            "leaky_relu": nn.LeakyReLU}[config.activation]()


def block(cin, cout, config, dim=2, stride=1):
    conv = nn.Conv2d if dim == 2 else nn.Conv3d
    groups = gcd(cout, 4)
    return nn.Sequential(
        conv(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(groups, cout), activation(config),
        conv(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(groups, cout), activation(config),
    )


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        ch = config.encoder_channels
        self.stages = nn.ModuleList(
            block(i, o, config, stride=2) for i, o in zip((3, *ch[:-1]), ch)
        )

    def forward(self, x):
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class Classifier(nn.Module):
    """Единственный вход — тензор RGB. Размер выхода равен числу категорий."""
    def __init__(self, num_classes, config):
        super().__init__()
        self.encoder = Encoder(config)
        pool, h = config.pool_size, config.classifier_hidden
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((pool, pool)), nn.Flatten(),
            nn.Linear(config.encoder_channels[-1] * pool**2, h),
            activation(config), nn.Dropout(config.classifier_dropout), nn.Linear(h, num_classes),
        )

    def forward(self, x):
        return self.head(self.encoder(x)[-1])


class Lift(nn.Module):
    """Для каждого (y,x) предсказать признаки разных срезов по z."""
    def __init__(self, cin, cout, depth):
        super().__init__()
        self.project = nn.Conv2d(cin, cout * depth, 1)
        self.cout, self.depth = cout, depth

    def forward(self, x):
        b, _, h, w = x.shape
        return self.project(x).reshape(b, self.cout, self.depth, h, w)


class Up3D(nn.Module):
    def __init__(self, cin, cout, skip_in, skip_out, side, config):
        super().__init__()
        self.reduce = nn.Conv3d(cin, cout, 1)
        self.skip = Lift(skip_in, skip_out, side)
        self.refine = block(cout + skip_out, cout, config, dim=3)

    def forward(self, volume, feature):
        skip = self.skip(feature)
        up = F.interpolate(self.reduce(volume), size=skip.shape[2:],
                           mode="trilinear", align_corners=False)
        return self.refine(torch.cat((up, skip), dim=1))


class PartUNet(nn.Module):
    """[B,3,2R,2R] → логиты заполненности [B,1,R,R,R]."""
    def __init__(self, grid, config):
        super().__init__()
        enc, dec, skip = config.encoder_channels, config.decoder_channels, config.skip_channels
        pool, h, side = config.pool_size, config.unet_hidden, config.bottleneck_side
        self.encoder = Encoder(config)
        self.global_path = nn.Sequential(
            nn.AdaptiveAvgPool2d((pool, pool)), nn.Flatten(),
            nn.Linear(enc[-1] * pool**2, h), activation(config), nn.Dropout(config.unet_dropout),
            nn.Linear(h, dec[0] * side**3), nn.Unflatten(1, (dec[0], side, side, side)),
        )
        self.deep_skip = Lift(enc[3], skip[0], grid // 8)
        self.center = block(dec[0] + skip[0], dec[0], config, dim=3)
        self.up1 = Up3D(dec[0], dec[1], enc[2], skip[1], grid // 4, config)
        self.up2 = Up3D(dec[1], dec[2], enc[1], skip[2], grid // 2, config)
        self.up3 = Up3D(dec[2], dec[3], enc[0], skip[3], grid, config)
        self.out = nn.Conv3d(dec[3], 1, kernel_size=1)
        self.register_buffer("prior", torch.zeros(1, 1, grid, grid, grid))
        self.prior_weight = nn.Parameter(torch.tensor(float(config.prior_weight)))

    def forward(self, x):
        f0, f1, f2, f3 = self.encoder(x)
        deep = self.deep_skip(f3)
        coarse = F.interpolate(self.global_path(f3), size=deep.shape[2:],
                               mode="trilinear", align_corners=False)
        v = self.center(torch.cat((coarse, deep), dim=1))
        v = self.up1(v, f2)
        v = self.up2(v, f1)
        return self.out(self.up3(v, f0)) + self.prior_weight * self.prior
