"""Shared audio front-end for training AND inference (identical code path).

load_audio   -> mono float32 at 16 kHz (resampled exactly once)
make_windows -> fixed 2.0 s windows, 1.0 s hop. Clips shorter than a window are
                tiled (repeated) instead of zero-padded, so clip duration cannot
                leak into the features through padding length.
handcrafted  -> 222-d log-mel / MFCC / spectral statistics (fast baseline)
Embedder     -> PANNs Cnn14 2048-d embeddings, batched
"""
import librosa
import numpy as np
import torch

from backend import config

SR = config.AUDIO_SR
WIN = int(config.AUDIO_WINDOW_S * SR)
HOP = int(config.AUDIO_HOP_S * SR)


def load_audio(path):
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y.astype(np.float32)


def degrade_g711(y):
    """Simulate a CCTV microphone channel: 16 kHz -> 8 kHz, 8-bit G.711 mu-law, back to 16 kHz.
    Used for training augmentation and robustness tests (CCTV cameras typically send G.711 at 8 kHz)."""
    from scipy.signal import resample_poly
    mu = 255.0
    y8 = np.clip(resample_poly(y, 1, 2), -1, 1)
    q = np.round(np.sign(y8) * np.log1p(mu * np.abs(y8)) / np.log1p(mu) * 127) / 127
    y8 = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
    return resample_poly(y8, 2, 1).astype(np.float32)


def make_windows(y):
    """Return (windows[N, WIN], starts_s[N])."""
    if len(y) == 0:
        return np.zeros((0, WIN), np.float32), np.zeros(0)
    if len(y) <= WIN:
        reps = int(np.ceil(WIN / len(y)))
        return np.tile(y, reps)[:WIN][None, :], np.array([0.0])
    starts = list(range(0, len(y) - WIN + 1, HOP))
    if starts[-1] + WIN < len(y):  # cover the tail
        starts.append(len(y) - WIN)
    return np.stack([y[s:s + WIN] for s in starts]), np.array(starts) / SR


def rms_db(windows):
    return 20 * np.log10(np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1)) + 1e-12)


def handcrafted(w):
    """Feature vector for one window."""
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=w, sr=SR, n_fft=1024, hop_length=256, n_mels=64,
                                                             fmin=50, fmax=8000), ref=np.max)
    mfcc = librosa.feature.mfcc(S=mel, n_mfcc=20)
    d1 = librosa.feature.delta(mfcc)
    S = np.abs(librosa.stft(w, n_fft=1024, hop_length=256))
    spec = np.vstack([librosa.feature.spectral_centroid(S=S, sr=SR), librosa.feature.spectral_bandwidth(S=S, sr=SR),
                      librosa.feature.spectral_rolloff(S=S, sr=SR), librosa.feature.spectral_flatness(S=S),
                      librosa.feature.zero_crossing_rate(w, frame_length=1024, hop_length=256)[:, :S.shape[1]]])
    return np.concatenate([mel.mean(1), mel.std(1), mfcc.mean(1), mfcc.std(1), d1.mean(1), d1.std(1),
                           spec.mean(1), spec.std(1), np.percentile(mel.max(0), [10, 50, 90])]).astype(np.float32)


class Embedder:
    """Loads Cnn14 once; embeds windows in batches."""

    def __init__(self, batch_size=16):
        from backend.models.cnn14 import load_cnn14
        self.model = load_cnn14(config.CNN14_WEIGHTS)
        self.batch_size = batch_size

    def __call__(self, windows):
        return self.embed_with_tags(windows)[0]

    def embed_with_tags(self, windows):
        """-> (embeddings[N,2048], audioset_probs[N,527])"""
        embs, tags = [], []
        for i in range(0, len(windows), self.batch_size):
            e, t = self.model.embed(torch.from_numpy(np.ascontiguousarray(windows[i:i + self.batch_size])),
                                    with_tags=True)
            embs.append(e.numpy())
            tags.append(t.numpy())
        if not embs:
            return np.zeros((0, 2048), np.float32), np.zeros((0, 527), np.float32)
        return np.concatenate(embs), np.concatenate(tags)


# AudioSet indices (models/pretrained/audioset_class_labels_indices.csv)
AUDIOSET_CATTLE = 90   # "Cattle, bovinae"
AUDIOSET_MOO = 91      # "Moo"
AUDIOSET_ANIMAL = 72   # "Animal"
AUDIOSET_LIVESTOCK = 86  # "Livestock, farm animals, working animals"
# AudioSet tags often label cattle calls as generic "Animal"/"Roar", so the presence cue uses all four
AUDIOSET_ANIMAL_SOUND = [AUDIOSET_ANIMAL, AUDIOSET_LIVESTOCK, AUDIOSET_CATTLE, AUDIOSET_MOO]
