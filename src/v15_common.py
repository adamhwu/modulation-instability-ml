"""v15 common: budget ladder, selection sets, data access (clean track, as v14).

Sets (fixed seeds, built once; case IDs in results_v15/sets2_v15.npz / sets4_v15.npz):
  2-seed  candidates = non-band pool cases outside train (2,989), the old val / test sets, the band set and P3k.
          One permutation (rng 1501): VAL1k = first 1,000; R6k = train + next 2,989; R12k = R6k + next 5,978;
          R28k = R12k + next 16,544.  All non-band.  Held out: P3k (3,000), band (1,000).
  4-seed  candidates = every case outside P3k4, the v14 train4 (2,989) and the v14 val4 (70).
          One permutation (rng 1502): VAL1k4 = first 1,000; R6k4 = train4 + next 2,989; R12k4, R28k4 as above.
          (No band region is defined for 4 seeds: P3k4 is a random draw, so VAL1k4 and the R sets are random too.)
The first 2,989 cases of every R set are the v14 training cases, on which the v9 physics networks were fitted.
"""
import os, sys, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v14_common as W

ROOT = V.ROOT
V15 = os.path.join(ROOT, "results_v15")
CA15 = r"C:\Users\areeb\ml4sci_data\v15_cache"
for _d in (V15, CA15, os.path.join(V15, "queue"), os.path.join(V15, "logs"), os.path.join(V15, "final")):
    os.makedirs(_d, exist_ok=True)
SETS2 = os.path.join(V15, "sets2_v15.npz"); SETS4 = os.path.join(V15, "sets4_v15.npz")
BUDGET = dict(R6k=5978, R12k=11956, R28k=28500)
PAPER = {2: W.PAPER2, 4: W.PAPER4}
CELLS = ("T1", "T2", "T3", "T4", "T5", "T6")
jdump = V.jdump


def _ladder(base, cand, rng_seed):
    perm = np.random.default_rng(rng_seed).permutation(cand)
    out = dict(VAL1k=np.sort(perm[:1000])); a = 1000; cur = np.asarray(base)
    for k, n in BUDGET.items():
        add = n - len(cur); extra = np.sort(perm[a:a + add]); a += add
        out[k + "x"] = extra                                  # the cases this rung adds
        cur = np.concatenate([cur, extra]); out[k] = cur.copy()
    out["n_candidates"] = len(cand); out["n_unused"] = len(cand) - a
    return out


def sets2(D=None):
    if not os.path.exists(SETS2):
        D = D or V.get_data()
        pidx = np.asarray(D.pool["idx"]); nb = pidx[~D.is_band[pidx]]
        excl = np.concatenate([D.idx["train"], D.ds.raw["val"], D.ds.raw["test"], D.idx["band"], D.idx["P3k"]])
        cand = np.setdiff1d(nb, excl)
        s = _ladder(D.idx["train"], cand, 1501)
        for k in ("VAL1k", "R28k"):
            assert not np.isin(s[k], excl[len(D.idx["train"]):]).any() and not D.is_band[s[k]].any()
        assert not np.isin(s["VAL1k"], s["R28k"]).any() and len(np.unique(s["R28k"])) == 28500
        np.savez(SETS2, **s)
    z = np.load(SETS2)
    return {k: z[k] for k in z.files}


def sets4():
    if not os.path.exists(SETS4):
        import v13_s5 as S5
        s5 = np.load(S5.SETS); s14 = W.sets4()
        pool = np.concatenate([s5["fit"], s5["es"]])
        cand = np.setdiff1d(pool, np.concatenate([s14["train4"], s14["val4"]]))
        s = _ladder(s14["train4"], cand, 1502)
        assert not np.isin(s["R28k"], s5["P3k4"]).any() and not np.isin(s["VAL1k"], s5["P3k4"]).any()
        assert not np.isin(s["VAL1k"], s["R28k"]).any() and len(np.unique(s["R28k"])) == 28500
        np.savez(SETS4, **s)
    z = np.load(SETS4)
    return {k: z[k] for k in z.files}


class Exp:
    """Data access for one experiment.  Splits: R6k, R12k, R28k (training budgets), val (= VAL1k / VAL1k4),
    P3k / band (2-seed, locked), P3k4 (4-seed, locked)."""

    def __init__(self, exp):
        self.exp = exp; self.ns = exp; self._lab = {}
        if exp == 2:
            self.D = V.get_data(); self.K = self.D.K; s = sets2(self.D)
            self.idx = dict(R6k=s["R6k"], R12k=s["R12k"], R28k=s["R28k"], R6kx=s["R6kx"], R12kx=s["R12kx"], R28kx=s["R28kx"],
                            val=s["VAL1k"], P3k=self.D.idx["P3k"], band=self.D.idx["band"], train=self.D.idx["train"])
            self.held = "P3k"
        else:
            import v13_s5 as S5
            self.D = S5.D4(); self.K = self.D.K; s = sets4()
            self.idx = dict(R6k=s["R6k"], R12k=s["R12k"], R28k=s["R28k"], val=s["VAL1k"], P3k4=self.D.idx["P3k4"])
            self.held = "P3k4"

    def labels(self, split, maps=True):
        key = (split, maps)
        if key not in self._lab:
            if self.exp == 2:
                self._lab[key] = V.labels(self.D, self.idx[split], maps=maps)
            else:
                self._lab[key] = self.D.labels(self.idx[split], maps=maps)
        return self._lab[key]

    def enc_seeds(self, seeds):
        return W.enc2(self.D, seeds) if self.exp == 2 else W.enc4(self.K, seeds)

    def seed_out(self, seeds):
        return W.seed_out(seeds, self.K, self.ns)

    def f1(self):
        return V.factors(self.D)["f1"]


def c1_spec(E, pred, true):
    """mean per-case C1 (%), spectra in 'ours' units."""
    return 100 * float(V.pc_spec(E.D, pred, true)["C1"].mean())


def c1_map(E, pred, true):
    return 100 * float(V.pc_map(E.D, pred, true)["C1"].mean())


def c1_seeds(E, lam, dphi, seeds):
    L, P = W.pc_seeds(lam, dphi, W.lam_true(E.K, seeds, E.ns), W.dphi_true(seeds, E.ns), E.K["lam_max"] - E.K["lam_min"])
    return 100 * float(L["C1"].mean()), 100 * float(P["C1"].mean())


def note(text):
    """Append a time-stamped block to NOTES_v15.md (UTF-8)."""
    with open(os.path.join(V15, "NOTES_v15.md"), "a", encoding="utf-8") as f:
        f.write(f"\n{text.rstrip()}\n")


if __name__ == "__main__":
    t0 = time.time()
    s2, s4 = sets2(), sets4()
    info = {}
    for nm, s in (("2-seed", s2), ("4-seed", s4)):
        info[nm] = {k: (int(v) if v.ndim == 0 else int(len(v))) for k, v in s.items()}
        print(nm, info[nm])
    jdump(info, os.path.join(V15, "sets_v15.json"))
    for nm, s in (("sets2_v15_ids.csv", s2), ("sets4_v15_ids.csv", s4)):        # case IDs as text: case, VAL1k, smallest R set
        with open(os.path.join(V15, nm), "w", encoding="utf-8") as f:
            f.write("case_id,set\n")
            for i in s["VAL1k"]:
                f.write(f"{int(i)},VAL1k\n")
            for i in s["R6k"]:
                f.write(f"{int(i)},R6k\n")
            for k in ("R12kx", "R28kx"):
                for i in s[k]:
                    f.write(f"{int(i)},{k[:-1]}\n")
    print(f"done in {time.time() - t0:.1f} s")
