"""Pure-Python downloaders and loaders for public real-data benchmarks (v0.2.0).

Supports:
  - Fashion-MNIST (60k train / 10k test, 28x28 grayscale, 10 classes)
  - CIFAR-10 (50k train / 10k test, 32x32x3 RGB, 10 classes)
  - Tiny-Shakespeare (~1.1 MB ASCII character corpus)

Raw downloads are cached strictly outside the git repository via ``SMR_DATA_DIR``
(default: ``~/.cache/small_matrix_rmt_data``). Zero ``torchvision`` dependency.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import pickle
import struct
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def get_data_dir() -> Path:
    """Resolve external cache directory without hardcoding local machine paths."""
    env_dir = os.environ.get("SMR_DATA_DIR")
    base = Path(env_dir).expanduser() if env_dir else (Path.home() / ".cache" / "small_matrix_rmt_data")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_fallbacks(
    urls: Sequence[str],
    dest: Path,
    min_bytes: int,
    timeout: int = 120,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    last_err: Exception | None = None
    for url in urls:
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "small-matrix-weight-physics/0.2.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
            sz = part.stat().st_size
            if sz < min_bytes:
                raise RuntimeError(f"Downloaded file too small ({sz} < {min_bytes} bytes) from {url}")
            part.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
            last_err = exc
            if part.exists():
                part.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {dest.name} from all mirrors; last error: {last_err}")


# ---------------------------------------------------------------------------
# Fashion-MNIST (IDX .gz format, zero torchvision required)
# ---------------------------------------------------------------------------

_FMNIST_FILES: Dict[str, Tuple[int, List[str]]] = {
    "train-images-idx3-ubyte.gz": (
        20_000_000,
        [
            "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz",
            "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-images-idx3-ubyte.gz",
        ],
    ),
    "train-labels-idx1-ubyte.gz": (
        20_000,
        [
            "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-labels-idx1-ubyte.gz",
            "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/train-labels-idx1-ubyte.gz",
        ],
    ),
    "t10k-images-idx3-ubyte.gz": (
        3_000_000,
        [
            "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-images-idx3-ubyte.gz",
            "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-images-idx3-ubyte.gz",
        ],
    ),
    "t10k-labels-idx1-ubyte.gz": (
        4_000,
        [
            "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-labels-idx1-ubyte.gz",
            "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/t10k-labels-idx1-ubyte.gz",
        ],
    ),
}

FMNIST_CLASSES: Tuple[str, ...] = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)


def _read_idx_images(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Bad IDX image magic {magic} in {gz_path}")
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    return buf.reshape(n, 1, rows, cols).copy()


def _read_idx_labels(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Bad IDX label magic {magic} in {gz_path}")
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    if buf.size != n:
        raise ValueError(f"Label count mismatch in {gz_path}: {buf.size} != {n}")
    return buf.astype(np.int64).copy()


def load_fashion_mnist(normalize: bool = True) -> Dict[str, Any]:
    """Load real Fashion-MNIST (60k train / 10k test, shape ``(N, 1, 28, 28)``)."""
    root = get_data_dir() / "fashion_mnist"
    paths: Dict[str, Path] = {}
    for fname, (min_b, urls) in _FMNIST_FILES.items():
        paths[fname] = _download_with_fallbacks(urls, root / fname, min_bytes=min_b)

    x_tr = _read_idx_images(paths["train-images-idx3-ubyte.gz"]).astype(np.float32) / 255.0
    y_tr = _read_idx_labels(paths["train-labels-idx1-ubyte.gz"])
    x_te = _read_idx_images(paths["t10k-images-idx3-ubyte.gz"]).astype(np.float32) / 255.0
    y_te = _read_idx_labels(paths["t10k-labels-idx1-ubyte.gz"])

    assert x_tr.shape == (60000, 1, 28, 28) and x_te.shape == (10000, 1, 28, 28)
    assert y_tr.shape == (60000,) and y_te.shape == (10000,)

    mean = float(x_tr.mean())
    std = float(x_tr.std())
    if normalize:
        x_tr = (x_tr - mean) / max(std, 1e-6)
        x_te = (x_te - mean) / max(std, 1e-6)

    return {
        "name": "fashion_mnist",
        "X_train": x_tr,
        "y_train": y_tr,
        "X_test": x_te,
        "y_test": y_te,
        "classes": FMNIST_CLASSES,
        "mean": mean,
        "std": std,
        "sha256_train_images": _sha256(paths["train-images-idx3-ubyte.gz"]),
    }


# ---------------------------------------------------------------------------
# CIFAR-10 (Python tarball from Toronto CS with mirrors)
# ---------------------------------------------------------------------------

CIFAR10_URLS: List[str] = [
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "https://ossci-datasets.s3.amazonaws.com/cifar/cifar-10-python.tar.gz",
]

CIFAR10_CLASSES: Tuple[str, ...] = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def _load_cifar_batch(tf: tarfile.TarFile, member_name: str) -> Tuple[np.ndarray, np.ndarray]:
    f = tf.extractfile(member_name)
    if f is None:
        raise FileNotFoundError(f"Missing {member_name} inside CIFAR-10 tarball")
    with f:
        d = pickle.load(f, encoding="bytes")
    imgs = d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    lbls = np.asarray(d[b"labels"], dtype=np.int64)
    return imgs, lbls


def load_cifar10(normalize: bool = True) -> Dict[str, Any]:
    """Load real CIFAR-10 (50k train / 10k test, shape ``(N, 3, 32, 32)``)."""
    root = get_data_dir() / "cifar10"
    tar_path = _download_with_fallbacks(
        CIFAR10_URLS,
        root / "cifar-10-python.tar.gz",
        min_bytes=160_000_000,
        timeout=240,
    )

    tr_x_list, tr_y_list = [], []
    with tarfile.open(tar_path, "r:gz") as tf:
        for i in range(1, 6):
            xi, yi = _load_cifar_batch(tf, f"cifar-10-batches-py/data_batch_{i}")
            tr_x_list.append(xi)
            tr_y_list.append(yi)
        x_te, y_te = _load_cifar_batch(tf, "cifar-10-batches-py/test_batch")

    x_tr = np.concatenate(tr_x_list, axis=0)
    y_tr = np.concatenate(tr_y_list, axis=0)
    assert x_tr.shape == (50000, 3, 32, 32) and x_te.shape == (10000, 3, 32, 32)
    assert y_tr.shape == (50000,) and y_te.shape == (10000,)

    mean = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    std = x_tr.std(axis=(0, 2, 3), keepdims=True)
    if normalize:
        x_tr = (x_tr - mean) / np.maximum(std, 1e-6)
        x_te = (x_te - mean) / np.maximum(std, 1e-6)

    return {
        "name": "cifar10",
        "X_train": x_tr,
        "y_train": y_tr,
        "X_test": x_te,
        "y_test": y_te,
        "classes": CIFAR10_CLASSES,
        "mean": mean.ravel().tolist(),
        "std": std.ravel().tolist(),
        "sha256_tar": _sha256(tar_path),
    }


# ---------------------------------------------------------------------------
# Tiny-Shakespeare (~1.1 MB Karpathy input.txt)
# ---------------------------------------------------------------------------

SHAKESPEARE_URLS: List[str] = [
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt",
]


def load_tiny_shakespeare(train_frac: float = 0.90) -> Dict[str, Any]:
    """Load real Tiny-Shakespeare text corpus encoded as integer char IDs."""
    root = get_data_dir() / "tiny_shakespeare"
    txt_path = _download_with_fallbacks(
        SHAKESPEARE_URLS,
        root / "input.txt",
        min_bytes=1_000_000,
    )
    text = txt_path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    ids = np.fromiter((stoi[ch] for ch in text), dtype=np.int64, count=len(text))
    split = int(train_frac * len(ids))
    return {
        "name": "tiny_shakespeare",
        "text_len": len(text),
        "vocab_size": len(chars),
        "chars": chars,
        "stoi": stoi,
        "itos": itos,
        "train_ids": ids[:split],
        "val_ids": ids[split:],
        "all_ids": ids,
        "sha256": _sha256(txt_path),
    }


# ---------------------------------------------------------------------------
# Leakage-Free PCA Feature Projection (Fit Strictly on Training Split)
# ---------------------------------------------------------------------------

def fit_pca_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    n_components: int,
    whiten: bool = False,
    standardize_out: bool = True,
) -> Dict[str, Any]:
    """Fit PCA strictly on flattened ``X_train`` and project train/test splits."""
    x_tr_f = X_train.reshape(X_train.shape[0], -1).astype(np.float64)
    x_te_f = X_test.reshape(X_test.shape[0], -1).astype(np.float64)
    mu = x_tr_f.mean(axis=0, keepdims=True)
    x_tr_c = x_tr_f - mu
    x_te_c = x_te_f - mu

    # Covariance eigendecomposition (fast & exact for 784 and 3072 dims)
    cov = (x_tr_c.T @ x_tr_c) / max(float(x_tr_c.shape[0] - 1), 1.0)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    k = int(n_components)
    comps = eigvecs[:, :k]
    var_k = eigvals[:k]
    tot_var = float(np.sum(eigvals))
    explained_ratio = float(np.sum(var_k) / max(tot_var, 1e-30))

    z_tr = x_tr_c @ comps
    z_te = x_te_c @ comps

    if whiten or standardize_out:
        scale = np.sqrt(np.maximum(var_k, 1e-12))[None, :]
        z_tr = z_tr / scale
        z_te = z_te / scale

    return {
        "Z_train": z_tr.astype(np.float32),
        "Z_test": z_te.astype(np.float32),
        "explained_variance_ratio": explained_ratio,
        "n_components": k,
    }


def verify_all_datasets() -> Dict[str, Any]:
    """Download/load and summarize all three public real datasets."""
    fm = load_fashion_mnist(normalize=True)
    cf = load_cifar10(normalize=True)
    sh = load_tiny_shakespeare(train_frac=0.90)
    return {
        "data_dir": str(get_data_dir()),
        "fashion_mnist": {
            "X_train_shape": list(fm["X_train"].shape),
            "X_test_shape": list(fm["X_test"].shape),
            "n_classes": len(np.unique(fm["y_train"])),
            "sha256": fm["sha256_train_images"],
        },
        "cifar10": {
            "X_train_shape": list(cf["X_train"].shape),
            "X_test_shape": list(cf["X_test"].shape),
            "n_classes": len(np.unique(cf["y_train"])),
            "sha256": cf["sha256_tar"],
        },
        "tiny_shakespeare": {
            "text_len": sh["text_len"],
            "vocab_size": sh["vocab_size"],
            "train_len": int(sh["train_ids"].size),
            "val_len": int(sh["val_ids"].size),
            "sha256": sh["sha256"],
        },
    }


if __name__ == "__main__":
    import json

    summary = verify_all_datasets()
    print(json.dumps(summary, indent=2))
