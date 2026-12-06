"""Selected current numerical functions extracted from the original notebook; see provenance."""
import numpy as np
def create_Rtx(quan, min_val=2.5, max_val=4):
    T = 60
    N = len(quan)
    (quan_min, quan_max) = (quan.min(), quan.max())
    Rt0 = min_val + (quan - quan_min) / (quan_max - quan_min) * (max_val - min_val)
    k = 0.2
    t0 = T / 2
    floor = 1.5
    time = np.arange(T).reshape(-1, 1)
    sigmoid = 1 / (1 + np.exp(k * (time - t0)))
    Rtx = floor + sigmoid * (Rt0 - floor).reshape(1, -1)
    return Rtx
