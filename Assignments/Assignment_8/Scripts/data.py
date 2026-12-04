"""
Data for STAT546 HW8.

Q1  y = 5 x2 / (1 + x1^2) + 5 sin(x3 x4) + 2 x5 + 0 x6 + ... + 0 x10 + e,  x_j, e iid N(0, 1).
Q2  y = 1 if exp(x1) + x2^2 + 5 sin(x3 x4) - 3 + 0 x5 + ... + 0 x10 > 0, else 0, with x_j iid
    N(0, 1); each dataset has equally many 1s and 0s, obtained by rejection: draws are generated
    in order and a draw is kept only while its class still has room.
Q3  Statlog Landsat Satellite (UCI 146): 4,435 training and 2,000 test pixels, 36 features
    (4 spectral bands x 3 x 3 neighbourhood), 6 classes coded 1, 2, 3, 4, 5, 7.
Q4  MNIST: 60,000 training and 10,000 test images of 28 x 28 pixels.

The raw files were downloaded once into Data/raw (Landsat from the UCI repository; MNIST from the
CVDF mirror of the original IDX files). Variables are numbered from 1 in the report and from 0 in
the code.
"""

import gzip

import numpy as np

from common import DATA_DIR

P = 10
RELEVANT_Q1 = np.array([0, 1, 2, 3, 4])   # x1, ..., x5
RELEVANT_Q2 = np.array([0, 1, 2, 3])      # x1, ..., x4
LANDSAT_CLASSES = np.array([1, 2, 3, 4, 5, 7])
LANDSAT_NAMES = ["red soil", "cotton crop", "grey soil", "damp grey soil", "soil with vegetation stubble",
                 "very damp grey soil"]


def q1_mean(X):
    return 5 * X[:, 1] / (1 + X[:, 0] ** 2) + 5 * np.sin(X[:, 2] * X[:, 3]) + 2 * X[:, 4]


def q2_score(X):
    return np.exp(X[:, 0]) + X[:, 1] ** 2 + 5 * np.sin(X[:, 2] * X[:, 3]) - 3


def simulate_q1(n, rng):
    X = rng.standard_normal((n, P))
    return X, q1_mean(X) + rng.standard_normal(n)


def simulate_q2(n, rng):
    """n draws with n / 2 in each class, by rejection."""
    if n % 2:
        raise ValueError("n must be even.")
    keep, count = [], {0: 0, 1: 0}
    while len(keep) < n:
        X = rng.standard_normal((4 * n, P))
        y = (q2_score(X) > 0).astype(int)
        for x, label in zip(X, y):
            if count[label] < n // 2:
                keep.append((x, label))
                count[label] += 1
    X = np.array([k[0] for k in keep])
    return X, np.array([k[1] for k in keep])


def q1_dataset(k, n_train=1000, n_test=1000):
    """Dataset k (1-10 for the study, 0 for the pilot used to choose settings), with an independent
    test set from the same model."""
    rng = np.random.default_rng([546, 1, k])
    return simulate_q1(n_train, rng) + simulate_q1(n_test, rng)


def q2_dataset(k, n_train=1000, n_test=1000):
    rng = np.random.default_rng([546, 2, k])
    return simulate_q2(n_train, rng) + simulate_q2(n_test, rng)


def _standardise(train, test):
    mean, sd = train.mean(axis=0), train.std(axis=0)
    return (train - mean) / sd, (test - mean) / sd


def load_landsat():
    """Features standardised with the training means and SDs; classes recoded to 0-5."""
    raw = DATA_DIR / "raw"
    tr = np.loadtxt(raw / "sat.trn")
    te = np.loadtxt(raw / "sat.tst")
    Xtr, Xte = _standardise(tr[:, :-1], te[:, :-1])
    code = {c: i for i, c in enumerate(LANDSAT_CLASSES)}
    return Xtr, np.array([code[int(c)] for c in tr[:, -1]]), Xte, np.array([code[int(c)] for c in te[:, -1]])


def _idx(path):
    """Read an IDX file (the MNIST format): magic number, dimensions, then unsigned bytes."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    if data[:3] != b"\x00\x00\x08":
        raise ValueError(f"{path} is not an unsigned-byte IDX file.")
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist():
    """Pixels scaled to [0, 1] as float32 rows of 784; labels 0-9. Cached in Data/mnist.npz."""
    cache = DATA_DIR / "mnist.npz"
    if not cache.exists():
        raw = DATA_DIR / "raw"
        arrays = {name: _idx(raw / f"{stem}.gz") for name, stem in [
            ("Xtr", "train-images-idx3-ubyte"), ("ytr", "train-labels-idx1-ubyte"),
            ("Xte", "t10k-images-idx3-ubyte"), ("yte", "t10k-labels-idx1-ubyte")]}
        np.savez_compressed(cache, **arrays)
    d = np.load(cache)
    return (d["Xtr"].reshape(-1, 784).astype(np.float32) / 255, d["ytr"].astype(np.int64),
            d["Xte"].reshape(-1, 784).astype(np.float32) / 255, d["yte"].astype(np.int64))
