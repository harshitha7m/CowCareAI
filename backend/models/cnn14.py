"""PANNs Cnn14 (16 kHz variant) used as a frozen audio embedding extractor.

Architecture reproduced from Kong et al., "PANNs: Large-Scale Pretrained Audio
Neural Networks for Audio Pattern Recognition" (2020), code: github.com/qiuqiangkong/audioset_tagging_cnn
(MIT licence). Weights: Cnn14_16k_mAP=0.438.pth (Zenodo record 3987831), pretrained on AudioSet.

Only the 2048-d embedding (output of fc1) is used; the AudioSet head is kept so
the checkpoint loads strictly, which proves the architecture matches the weights.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import LogmelFilterBank, Spectrogram


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x, pool_size=(2, 2)):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class Cnn14(nn.Module):
    def __init__(self, sample_rate=16000, window_size=512, hop_size=160, mel_bins=64, fmin=50, fmax=8000,
                 classes_num=527):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(n_fft=window_size, hop_length=hop_size, win_length=window_size,
                                                 window="hann", center=True, pad_mode="reflect",
                                                 freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin,
                                                 fmax=fmax, ref=1.0, amin=1e-10, top_db=None,
                                                 freeze_parameters=True)
        self.bn0 = nn.BatchNorm2d(64)
        chans = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(chans[i], chans[i + 1]))
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)

    @torch.no_grad()
    def embed(self, waveform, with_tags=False):
        """waveform: (batch, samples) float32 at 16 kHz -> (batch, 2048) embedding
        [, (batch, 527) AudioSet clip-wise probabilities]."""
        x = self.logmel_extractor(self.spectrogram_extractor(waveform))  # (B,1,T,64)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(1, 6):
            x = getattr(self, f"conv_block{i}")(x, pool_size=(2, 2))
        x = self.conv_block6(x, pool_size=(1, 1))
        x = torch.mean(x, dim=3)
        x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
        emb = F.relu_(self.fc1(x))
        if with_tags:
            return emb, torch.sigmoid(self.fc_audioset(emb))
        return emb


def clean_checkpoint(src: Path, dst: Path):
    """One-off: copy only the tensors out of the official checkpoint (which also pickles a sampler)."""
    sd = torch.load(src, map_location="cpu", weights_only=False)["model"]
    torch.save({k: v for k, v in sd.items()}, dst)


def load_cnn14(weights: Path, threads: int = 0) -> Cnn14:
    clean = weights.with_name(weights.stem + ".state.pt")
    if not clean.exists():
        clean_checkpoint(weights, clean)
    model = Cnn14()
    model.load_state_dict(torch.load(clean, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    if threads:
        torch.set_num_threads(threads)
    return model
