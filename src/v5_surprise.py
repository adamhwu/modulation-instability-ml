"""v5 arm (c) preparation: step-doubling surprise profile of the from-scratch (a) model.

    python src/v5_surprise.py [run name, default a_s0]
For layer pairs (k, k+1), k = 0, 2, ..., 74: one merged double step (both layers' linear operators,
summed Kerr phase, both branch log-factors on the same field) against the two single steps; relative
difference in the MI band (same definition as v4 P0b), 10 non-band val cases, 64 shots.
The value belongs to the boundary between the two layers (boundary k+1 at (k+1) * 5 m).
Split boundaries = the two highest values at least 5 layers apart.  Writes results_v5/surprise_a.json.
"""
import os, sys, json, math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
from v5_common import V5, CK5, DEV
import train_v5 as T

MIN_SEP = 5


@torch.no_grad()
def profile(model, va, n_cases=10, shots=64):
    base = model.base; rt = model.routes[0]; ps = model.psets[0]
    N = model.cfg.N; band = base.band_idx
    seeds, idx = va["seeds"][:n_cases], va["idx"][:n_cases]
    bank = dict(xi=T.draw_xi(shots, N, torch.Generator().manual_seed(11)))
    xi = bank["xi"]
    pd = base.pump_drift(idx)
    Af = base.input_field(seeds, xi[:, :N], xi[:, N].imag * math.sqrt(2.0))
    o = rt.ops(model, pd)
    Hh, gdz = o["Hh"], o["gdz"]

    def double(Af, k):
        h = Hh[k] * Hh[k + 1]
        Af = Af * h
        A = torch.fft.ifft(Af, norm="ortho")
        A = A * torch.exp(1j * (gdz[:, k] + gdz[:, k + 1])[:, None, None] * (A.real ** 2 + A.imag ** 2))
        Af = torch.fft.fft(A, norm="ortho")
        terms = [(i, w) for kk in (k, k + 1) for i, w in rt.br[kk]]
        if terms:
            Ab = Af.index_select(-1, band)
            x = F.layer_norm(torch.log(Ab.real ** 2 + Ab.imag ** 2 + 1e-8), (base.nb,))
            lf = 0
            for i, w in terms:
                a, b = ps.branches[i](x).chunk(2, -1)
                lf = lf + w * torch.complex(model.cfg.b_amp * torch.tanh(a), b)
            Af = Af.index_copy(-1, band, Ab * torch.exp(lf))
        return Af * h

    rel, relf, bnd = [], [], []
    for k in range(0, rt.K - 1, 2):
        two = model._sub(0, model._sub(0, Af, k, Hh, gdz), k + 1, Hh, gdz)
        one = double(Af, k)
        d = one - two
        rel.append(float((d.index_select(-1, band).abs().pow(2).sum(-1) / two.index_select(-1, band).abs().pow(2).sum(-1)).sqrt().mean()))
        relf.append(float((d.abs().pow(2).sum(-1) / two.abs().pow(2).sum(-1)).sqrt().mean()))
        bnd.append(k + 1)
        Af = two
    return bnd, rel, relf


def pick(bnd, rel, min_sep=MIN_SEP):
    out = []
    for i in np.argsort(-np.asarray(rel)):
        if all(abs(bnd[i] - b) >= min_sep for b in out):
            out.append(int(bnd[i]))
        if len(out) == 2:
            break
    return sorted(out)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "a_s0"
    D = C.V5Data()
    va = D.torch("val_nb")
    model = T.build("a", D)
    ck = torch.load(os.path.join(CK5, f"{name}_best.pt"), map_location=DEV, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    bnd, rel, relf = profile(model, va)
    sb = pick(bnd, rel)
    dz_m = model.routes[0].dz * 1000
    C.jdump(dict(model=name, boundaries=bnd, z_m=[b * dz_m for b in bnd], rel_band=rel, rel_full=relf, split_bounds=sb,
                 split_z_m=[b * dz_m for b in sb], rule=f"two highest step-doubling values >= {MIN_SEP} layers apart", n_cases=10, shots=64),
            os.path.join(V5, "surprise_a.json"))
    print("surprise (MI band) min/median/max", min(rel), float(np.median(rel)), max(rel))
    print("split boundaries", sb, "at z =", [b * dz_m for b in sb], "m", flush=True)


if __name__ == "__main__":
    main()
