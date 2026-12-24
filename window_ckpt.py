"""Checkpointed version of window.py for large ranges on a small machine.

Cell sums are computed in chunks of CH cells and saved to cells/k{k}_s{SHIFT}/c{j}.npy,
so a run that is killed resumes where it stopped.  When all chunks of a range
exist, the windows LB/UB are formed exactly as in window.py and the summary line
is appended to run_ckpt.txt.

usage: python window_ckpt.py k0 k1 [C] [SHIFT] [CHLOG]
"""
import sys, math, time, os
import numpy as np
from window import primes_upto, cell_sums, windows, expected


def main():
    k0, k1 = int(sys.argv[1]), int(sys.argv[2])
    C = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    SHIFT = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    CH = 2 ** (int(sys.argv[5]) if len(sys.argv) > 5 else 16)
    P = primes_upto(math.isqrt(2 ** (k1 + 1)) + 10)
    for k in range(k0, k1):
        X0, X1 = 2 ** k, 2 ** (k + 1)
        hmax = C * math.sqrt(X1) * math.log(X1) ** 2
        g = 2 ** (int(math.log2(C * math.sqrt(X0) * math.log(X0) ** 2)) - SHIFT)
        bcells = max(1, 2 ** int(os.environ.get('BLOCKLOG', '20')) // g)
        assert CH % bcells == 0
        n_starts = (X1 - X0) // g
        ncell = n_starts + int(hmax // g) + 3
        nch = (ncell + CH - 1) // CH
        d = f"cells/k{k}_s{SHIFT}"
        os.makedirs(d, exist_ok=True)
        t = time.time()
        for j in range(nch):
            f = f"{d}/c{j}.npy"
            if os.path.exists(f):
                continue
            cs = cell_sums(X0 + j * CH * g, CH, g, bcells, P)
            np.save(f + ".tmp.npy", cs)
            os.replace(f + ".tmp.npy", f)
            print(f"k={k} chunk {j + 1}/{nch} [{time.time() - t:.0f}s]", flush=True)
        cs = np.concatenate([np.load(f"{d}/c{j}.npy") for j in range(nch)])
        F = np.concatenate(([0.0], np.cumsum(cs)))
        LB, UB = windows(X0, g, F, n_starts, C)
        i = int(np.argmin(LB)); xm = X0 + i * g
        iu = int(np.argmin(UB)); xu = X0 + iu * g
        stride = max(1, n_starts // 4096)
        np.save(f"ub_{k}_{C:g}.npy", UB[::stride][:4096].astype(np.float32))
        np.save(f"ubx_{k}_{C:g}.npy", np.stack([X0 + g * stride * np.arange(len(UB[::stride][:4096]), dtype=np.float64),
                                               UB[::stride][:4096]]))
        line = (f"{k:2d} g={g} SHIFT={SHIFT} minLB={LB.min():.5f} at {xm} minUB={UB.min():.5f} at {xu}"
                f" meanUB={UB.mean():.5f} sdUB={UB.std():.5f} avg={0.5 * (LB.mean() + UB.mean()):.5f}")
        print(line, flush=True)
        with open("run_ckpt.txt", "a") as fh:
            fh.write(line + "\n")
        del cs, F, LB, UB


if __name__ == "__main__":
    main()
