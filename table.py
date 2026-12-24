"""Smooth mean M_1 averaged over each range and at the location of the minimum."""
import numpy as np, mean_exact as me
xmin = {28: 527266816, 29: 904823296, 30: 2139959808, 31: 4103737344, 32: 7801091072,
        33: 17135398912, 34: 31809929216, 35: 66060218368, 36: 128935419904, 37: 269101629440}
for k, xm in xmin.items():
    xs = 2.0 ** k * (1 + (np.arange(16) + 0.5) / 16)
    avg = np.mean([sum(me.M(x)) for x in xs])
    print(f"{k} avgM={avg:.5f} M(xmin)={sum(me.M(float(xm))):.5f}", flush=True)
