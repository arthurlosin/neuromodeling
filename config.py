"""Архитектура и параметры оптимизации. Сохраняются вместе с каждой сетью."""
from dataclasses import dataclass


@dataclass
class Config:
    # Архитектура. Каналы кодировщика от высокого разрешения к низкому,
    # каналы декодировщика и его пропускных соединений в обратном порядке.
    encoder_channels: tuple[int, ...] = (16, 32, 48, 80)
    decoder_channels: tuple[int, ...] = (32, 24, 12, 6)
    skip_channels: tuple[int, ...] = (16, 8, 4, 2)
    pool_size: int = 3
    bottleneck_side: int = 4
    classifier_hidden: int = 128
    unet_hidden: int = 192
    classifier_dropout: float = 0.25
    unet_dropout: float = 0.10
    activation: str = "silu"     # silu, relu, gelu или leaky_relu
    prior_weight: float = 0.5
    prior_epsilon: float = 0.05

    # Оптимизатор и подбор порога заполненности объёма
    classifier_lr: float = 0.002
    shared_lr: float = 0.002
    unet_lr: float = 0.001
    weight_decay: float = 0.0001
    min_lr_fraction: float = 0.1
    gradient_clip: float = 5.0
    thresholds: tuple[float, ...] = (0.50, 0.45, 0.55, 0.40, 0.60, 0.35, 0.65, 0.30, 0.70)

    def __post_init__(self):
        for name in ("encoder_channels", "decoder_channels", "skip_channels"):
            channels = tuple(getattr(self, name))
            if len(channels) != 4 or not all(isinstance(n, int) and n > 0 for n in channels):
                raise ValueError(f"{name} должен содержать четыре положительных целых числа")
            setattr(self, name, channels)
        if min(self.pool_size, self.bottleneck_side, self.classifier_hidden, self.unet_hidden) < 1:
            raise ValueError("Размеры скрытых слоёв должны быть положительными")
        self.activation = self.activation.lower()
        if self.activation not in ("silu", "relu", "gelu", "leaky_relu"):
            raise ValueError(f"Неизвестная активация {self.activation}")
        if not all(0 <= d < 1 for d in (self.classifier_dropout, self.unet_dropout)):
            raise ValueError("dropout должен быть в диапазоне [0, 1)")
        if not 0 < self.prior_epsilon < 0.5:
            raise ValueError("prior_epsilon должен быть между 0 и 0.5")
        if min(self.classifier_lr, self.shared_lr, self.unet_lr, self.gradient_clip) <= 0:
            raise ValueError("Скорости обучения и gradient_clip должны быть положительными")
        if self.weight_decay < 0 or not 0 <= self.min_lr_fraction <= 1:
            raise ValueError("Проверьте weight_decay и min_lr_fraction")
        self.thresholds = tuple(self.thresholds)
        if not self.thresholds or not all(0 < x < 1 for x in self.thresholds):
            raise ValueError("Нужны пороги строго между 0 и 1")

    @classmethod
    def previous_version(cls):
        """Архитектура первой версии для чтения уже обученных весов."""
        return cls(encoder_channels=(16, 32, 48, 80), decoder_channels=(32, 24, 12, 6),
                   skip_channels=(16, 8, 4, 2), pool_size=3, bottleneck_side=4,
                   classifier_hidden=128, unet_hidden=192, activation="silu",
                   classifier_dropout=0.25, unet_dropout=0.1)
