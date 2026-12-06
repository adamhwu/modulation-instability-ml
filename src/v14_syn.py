"""v14 synthetic bank: clean-bridge predictions at random seeds + the residual bank of the real training cases.

    python src/v14_syn.py 0 1          (GPU queue job; synthetic physics chunks to include)
Residual bank = measured - clean bridge on the 2,989 training cases (spectrum, map strict upper triangle).  The heads
were fitted on these cases, so in-sample residuals are a little small; each part is inflated by
RMS(val residual) / RMS(train residual) on the 70 val cases.
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v14_common as W
import v14_bridge as BR

IU = np.triu_indices(82, 1)


def main():
    chunks = [int(c) for c in sys.argv[1:]]
    t0 = time.time()
    D = V.get_data()
    res = {}
    for split in ("train", "val_nb"):
        lab = V.labels(D, D.idx[split])
        ps, pm = BR.predict(split)
        res[split] = (lab["spec"] - ps, (lab["map"] - pm)[:, IU[0], IU[1]])
    rms = lambda a: float(np.sqrt(np.mean(np.square(a, dtype=np.float64))))
    infl_s = rms(res["val_nb"][0]) / rms(res["train"][0]); infl_m = rms(res["val_nb"][1]) / rms(res["train"][1])
    seeds, bs, bm = [], [], []
    for c in chunks:
        ps, pm = BR.predict(f"syn{c}")
        seeds.append(W.load_phys("L1_s0", f"syn{c}")["seeds"]); bs.append(ps); bm.append(pm[:, IU[0], IU[1]].astype(np.float16))
    np.savez(os.path.join(W.CA14, "syn_bank.tmp.npz"), seeds=np.concatenate(seeds), bspec=np.concatenate(bs).astype(np.float32), bmap=np.concatenate(bm),
             rspec=res["train"][0].astype(np.float32), rmap=res["train"][1].astype(np.float16), infl_s=infl_s, infl_m=infl_m, chunks=np.array(chunks))
    os.replace(os.path.join(W.CA14, "syn_bank.tmp.npz"), os.path.join(W.CA14, "syn_bank.npz"))
    info = dict(chunks=chunks, n_syn=int(sum(len(s) for s in seeds)), infl_s=infl_s, infl_m=infl_m,
                rms_train_spec=rms(res["train"][0]), rms_val_spec=rms(res["val_nb"][0]), rms_train_map=rms(res["train"][1]), rms_val_map=rms(res["val_nb"][1]),
                minutes=(time.time() - t0) / 60)
    W.jdump(info, os.path.join(W.V14, "syn_bank.json"))
    print("syn bank", info, flush=True)


if __name__ == "__main__":
    main()
