"""Data loading for the Boussafa et al. 2025 experimental 2-seed MI dataset.

Reads only what is needed from the 3.3 GB HDF5 file and caches a small npz:
seeds (lambda1, lambda2, phi1, phi2), mean spectra (82 pts), Pearson maps (82x82,
rescaled to [0,1]), case indices, and the fixed train/val/test split.
"""
import os
import json
import numpy as np

H5_PATH = os.environ.get("MI_H5", r"C:\Users\areeb\ml4sci_data\ANN_experimental_data_2_seeds.h5")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "results", "data_cache.npz")

SPLIT_SEED = 1234
N_TRAIN, N_VAL, N_TEST = 300, 100, 200


def _orient(arr, n_cases):
    """Return array with the case axis first (MATLAB files are often transposed)."""
    arr = np.asarray(arr)
    if arr.shape[0] == n_cases:
        return arr
    ax = [i for i, s in enumerate(arr.shape) if s == n_cases]
    assert ax, f"no case axis of length {n_cases} in {arr.shape}"
    return np.moveaxis(arr, ax[-1], 0)


def inspect(path=H5_PATH):
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out[name] = dict(shape=obj.shape, dtype=str(obj.dtype), chunks=obj.chunks,
                                 compression=obj.compression)
        f.visititems(visit)
    return out


def build_cache(path=H5_PATH, force=False):
    if os.path.exists(CACHE) and not force:
        return load_cache()
    import h5py
    with h5py.File(path, "r") as f:
        seeds_raw = f["seed/Seed_parameters"][()]
        n_cases = max(seeds_raw.shape)
        seeds = _orient(seeds_raw, n_cases).astype(np.float64)
        spec = _orient(f["spectrum/Spectrum_Intensity_avg"][()], n_cases).astype(np.float64)
        spec_wl = np.asarray(f["spectrum/Spectrum_Wavelength"][()]).ravel().astype(np.float64)
        corr_wl = np.asarray(f["correlation/Correlation_Wavelength"][()]).ravel().astype(np.float64)

        rng = np.random.default_rng(SPLIT_SEED)
        perm = rng.permutation(n_cases)
        tr = np.sort(perm[:N_TRAIN])
        va = np.sort(perm[N_TRAIN:N_TRAIN + N_VAL])
        te = np.sort(perm[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST])
        sel = np.sort(np.concatenate([tr, va, te]))

        dset = f["correlation/Correlation_Map"]
        shp = dset.shape
        case_ax = [i for i, s in enumerate(shp) if s == n_cases][-1]
        P = len(corr_wl)
        maps = np.empty((len(sel), P, P), np.float64)
        if case_ax == 2:
            # file is (82, 82, 60000), contiguous: read 82 contiguous slabs, pick columns
            for a in range(P):
                slab = dset[a, :, :]                 # (82, 60000)
                maps[:, :, a] = slab[:, sel].T
        else:
            for j, i in enumerate(sel):
                maps[j] = np.asarray(dset[int(i)])
    # MATLAB column-major -> h5py gives transposed 2D maps; maps are symmetric anyway.
    pos = {int(i): j for j, i in enumerate(sel)}
    np.savez_compressed(
        CACHE, seeds=seeds, spec=spec, spec_wl=spec_wl, corr_wl=corr_wl,
        sel=sel, maps=maps, train=tr, val=va, test=te,
        sel_pos=np.array([pos[int(i)] for i in sel]))
    return load_cache()


def load_cache():
    d = dict(np.load(CACHE))
    return d


class Dataset:
    """Holds the split; spectra normalized by one global constant (train max)."""

    def __init__(self):
        d = build_cache()
        self.raw = d
        self.wl = d["spec_wl"]
        self.corr_wl = d["corr_wl"]
        self.n_cases = d["seeds"].shape[0]
        sel = d["sel"]
        pos = {int(i): j for j, i in enumerate(sel)}
        # One global normalisation constant -> keeps per-case gain drift visible.
        self.spec_norm = float(np.percentile(d["spec"][d["train"]].max(1), 99))
        self.splits = {}
        for name in ("train", "val", "test"):
            idx = d[name]
            self.splits[name] = dict(
                idx=idx,
                seeds=d["seeds"][idx],
                spec=d["spec"][idx] / self.spec_norm,
                map=(d["maps"][[pos[int(i)] for i in idx]] + 1.0) / 2.0,  # Pearson -> [0,1]
            )

    def big_train(self, n):
        """Larger training set of n cases: the 300 standard train cases plus extra cases
        disjoint from val/test (same selection as the v1 MLP scaling runs, rng 99).
        Cached to results/train_n{n}.npz (val/test maps are never read here)."""
        path = os.path.join(ROOT, "results", f"train_n{n}.npz")
        d = self.raw
        if not os.path.exists(path):
            import h5py
            excl = set(np.concatenate([d["val"], d["test"]]).tolist())
            rng = np.random.default_rng(99)
            cand = np.array([i for i in rng.permutation(self.n_cases) if i not in excl])
            idx = np.sort(np.unique(np.concatenate([d["train"], cand[:max(0, n - len(d["train"]))]])))[:n]
            with h5py.File(H5_PATH, "r") as f:
                dset = f["correlation/Correlation_Map"]          # (82, 82, 60000), case axis last
                maps = np.empty((len(idx), 82, 82), np.float32)
                for a in range(82):                              # contiguous slabs
                    maps[:, :, a] = dset[a, :, :][:, idx].T
            np.savez(path, idx=idx, maps=maps)
        z = np.load(path)
        idx, maps = z["idx"], z["maps"]
        assert not set(idx.tolist()) & set(np.concatenate([d["val"], d["test"]]).tolist())
        self.splits[f"train_n{n}"] = dict(idx=idx, seeds=d["seeds"][idx], spec=d["spec"][idx] / self.spec_norm,
                                          map=(maps.astype(np.float64) + 1.0) / 2.0)
        return f"train_n{n}"

    def torch_split(self, name, device):
        import torch
        if name == "test" and os.environ.get("MI_TEST_UNLOCK") != "1":
            raise RuntimeError("test set is locked until the final evaluation (set MI_TEST_UNLOCK=1)")
        s = self.splits[name]
        return dict(
            idx=torch.tensor(s["idx"], dtype=torch.float32, device=device),
            seeds=torch.tensor(s["seeds"], dtype=torch.float32, device=device),
            spec=torch.tensor(s["spec"], dtype=torch.float32, device=device),
            map=torch.tensor(s["map"], dtype=torch.float32, device=device),
        )


if __name__ == "__main__":
    import sys
    info = inspect()
    print(json.dumps(info, indent=1, default=str))
    if "--build" in sys.argv:
        d = build_cache(force=True)
        for k, v in d.items():
            print(k, v.shape, v.dtype)
