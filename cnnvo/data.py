"""Loading voxel samples and 6-DoF displacement targets: train/test split, on-disk cache, Dataset and batch sampler."""
import os
import re
import zipfile
import zlib
from compression import zstd

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

# Target layout: 3 translational displacement components p[i+k] - p[i] (world frame), then a 3-component rotation
# vector log(R[i]^T R[i+k]) (body frame at the window start), over each sample's window of k ground truth intervals
AXIS_NAMES = ["dx", "dy", "dz", "rx", "ry", "rz"]
AXIS_TEX = [r"d_x", r"d_y", r"d_z", r"r_x", r"r_y", r"r_z"]
N_OUT = len(AXIS_NAMES)
LIN, ANG = slice(0, 3), slice(3, 6)

CACHE_DIR = "samples/cache"   # per-sample compressed voxels on disk, about the size of the .npz files themselves

# fork, because Python 3.14 defaults to forkserver, which would pickle the store into each worker
LOADER_KWARGS = dict(num_workers=8, multiprocessing_context="fork", persistent_workers=True)


def split_for(path, split_kwargs):
    """split_masks kwargs for one file, using its sequence's train_frac override if it has one."""
    seq = re.search(r"rpg_(.+)_windowlength\d+_6dofdisp_180x180\.npz$", os.path.basename(path)).group(1)
    kw = {k: v for k, v in split_kwargs.items() if k != "train_frac_by_seq"}
    kw["train_frac"] = split_kwargs.get("train_frac_by_seq", {}).get(seq, split_kwargs["train_frac"])
    if kw.get("shuffle"):
        # One seed per sequence, not per file: every window length of a sequence gets the same shuffle
        kw["seed"] = zlib.crc32(seq.encode()) + kw.get("seed", 0)
    return kw


def split_masks(n, k, train_frac=0.7, n_blocks=1, min_block_poses=100, shuffle=False, seed=0):
    """
    Assign the N = n_poses - k samples of one file to train or test, block by block.

    Each block of poses gives its first train_frac to train and the rest to test. With the default n_blocks=1
    this is one 70/30 cut, so the test set is one contiguous stretch at the end of each sequence (note: motion
    gets faster over time, so it tests on speeds faster than most of training). n_blocks > 1 interleaves them.
    Sample i spans poses i..i+k: samples that would cross a boundary are dropped so no events are shared.

    shuffle=True instead shuffles the start poses with the given seed and gives the first train_frac of them to
    train, the rest to test (n_blocks is ignored). Samples are assigned by start pose, so with the same seed every
    window length of a sequence splits alike. Neighbouring samples share events, so train and test overlap.
    """
    n_poses = n + k
    if shuffle:
        order = np.random.default_rng(seed).permutation(n_poses)
        in_train = np.zeros(n_poses, dtype=bool)
        in_train[order[:round(train_frac * n_poses)]] = True
        return in_train[:n].copy(), ~in_train[:n]
    n_blocks = max(1, min(n_blocks, n_poses // min_block_poses))  # short sequences get fewer blocks
    edges = np.linspace(0, n_poses, n_blocks + 1).astype(int)
    train, test = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for start, end in zip(edges[:-1], edges[1:]):
        cut = start + round(train_frac * (end - start))
        train[start:cut - k + 1] = True
        test[cut:end - k + 1] = True
    return train, test


def test_positions(path, split_kwargs):
    """Sample indices of one file's test samples, in the order the test set holds them."""
    with np.load(path) as d:
        n, k = len(d["displacements"]), int(d["windowlength"])
    return np.flatnonzero(split_masks(n, k, **split_for(path, split_kwargs))[1])


def build_cache(path, cache_dir=CACHE_DIR):
    """
    One-time conversion of one .npz into a file of individually zstd-compressed samples plus their byte offsets.

    The .npz is one deflate stream, which can only be read front to back; the cache can be read at any sample,
    so each batch loads just the samples it needs. Every sample is cached, so changing the split needs no rebuild.
    """
    stem = os.path.join(cache_dir, os.path.basename(path).removesuffix(".npz"))
    if os.path.exists(stem + ".offsets.npy"):    # written last, so it only exists once the cache is complete
        return stem
    os.makedirs(cache_dir, exist_ok=True)
    offsets = [0]
    with zipfile.ZipFile(path) as z, z.open("voxels.npy") as f, open(stem + ".zst", "wb") as out:
        version = np.lib.format.read_magic(f)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = read_header(f)
        sample_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        for _ in range(shape[0]):
            packed = zstd.compress(f.read(sample_bytes), level=1)
            out.write(packed)
            offsets.append(offsets[-1] + len(packed))
    np.save(stem + ".offsets.npy", np.array(offsets, dtype=np.int64))
    return stem


def read_split(path, split_kwargs, cache_dir=CACHE_DIR):
    """Train and test parts of one file: the memory-mapped cache, each sample's byte range in it, and targets."""
    stem = build_cache(path, cache_dir)
    with np.load(path) as d:   # only the small arrays are read, not voxels
        y = np.concatenate([d["displacements"], d["angular_displacements"]], axis=1)
        k = int(d["windowlength"])
    train, test = split_masks(len(y), k, **split_for(path, split_kwargs))
    blob = np.memmap(stem + ".zst", dtype=np.uint8, mode="r")   # on disk; the OS caches what fits in free RAM
    offsets = np.load(stem + ".offsets.npy")
    assert len(offsets) == len(y) + 1, (path, len(offsets), len(y))
    y = torch.from_numpy(y).float()
    pack = lambda mask: (blob, offsets[:-1][mask], offsets[1:][mask], y[mask])
    return {"train": pack(train), "test": pack(test)}


class VoxelStore(Dataset):
    """
    Samples from many files, compressed on disk and read and decompressed on access, one sample at a time.

    Only the byte offsets and targets are held in RAM, so the number of files is limited by disk space, not RAM.
    One memmap per file: forked DataLoader workers share it, and the OS page cache keeps recently read parts in RAM.
    """
    def __init__(self, files, seq_ids):
        # files: list of (memmapped cache, sample start offsets, end offsets, targets), seq_ids: sequence of each file
        self.blobs = [blob for blob, _, _, _ in files]
        counts = [len(starts) for _, starts, _, _ in files]
        self.starts = np.concatenate([starts for _, starts, _, _ in files])
        self.ends = np.concatenate([ends for _, _, ends, _ in files])
        self.file_ids = np.repeat(np.arange(len(files)), counts)
        self.seq_ids = np.repeat(seq_ids, counts)
        self.y = torch.cat([y for _, _, _, y in files])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        blob = self.blobs[self.file_ids[i]]
        raw = zstd.decompress(blob[self.starts[i]:self.ends[i]].tobytes())
        x = np.frombuffer(bytearray(raw), dtype=np.float32).reshape(10, 180, 180)  # time bins are Conv2d channels
        return torch.from_numpy(x), self.y[i]


class MixedBatchSampler(Sampler):
    """
    Shuffled batches that always contain every sequence, in proportion to its size but at least one sample each.

    A plain shuffle would leave most batches without the smallest sequences. Sequences that run out
    before the epoch ends start over in a new random order.
    """
    def __init__(self, seq_ids, batch_size):
        self.pools = [torch.from_numpy(np.flatnonzero(seq_ids == s)) for s in np.unique(seq_ids)]
        assert batch_size >= len(self.pools), "batch_size must be at least the number of sequences"
        self.n_batches = len(seq_ids) // batch_size
        # Largest-remainder split: sums exactly to batch_size, at least one sample per sequence
        shares = batch_size * np.array([len(p) for p in self.pools]) / len(seq_ids)
        quotas = np.maximum(1, np.floor(shares)).astype(int)
        remainders = shares - np.floor(shares)
        while quotas.sum() < batch_size:              # hand out leftover slots by largest remainder
            i = int(np.argmax(remainders)); quotas[i] += 1; remainders[i] = -np.inf
        while quotas.sum() > batch_size:              # only if the minimum of 1 overshoots: take from the largest
            quotas[int(np.argmax(quotas))] -= 1
        self.quotas = quotas.tolist()

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        columns = []
        for pool, quota in zip(self.pools, self.quotas):
            needed = quota * self.n_batches
            repeats = needed // len(pool) + 1
            order = torch.cat([pool[torch.randperm(len(pool))] for _ in range(repeats)])[:needed]
            columns.append(order.view(self.n_batches, quota))
        yield from torch.cat(columns, dim=1).tolist()
