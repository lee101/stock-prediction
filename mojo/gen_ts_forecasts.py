import sys, os, glob, time, numpy as np, pandas as pd, torch
sys.path.insert(0, "mojo")
import torch_fast as tf
from timestral import TimestralForecaster
src, out = sys.argv[1], sys.argv[2]
ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 512
nbars = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
k = int(sys.argv[5]) if len(sys.argv) > 5 else 1
B = 1024
os.makedirs(out, exist_ok=True)
fc = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cuda", per_shot_horizon_patches=1)
W = tf.prep_weights(fc.model, torch.float16)
del fc
for f in sorted(glob.glob(f"{src}/*.csv")):
    sym = os.path.basename(f)[:-4]
    o = f"{out}/{sym}.npz"
    if os.path.exists(o): continue
    try:
        d = pd.read_csv(f, usecols=["timestamp", "close"])
    except ValueError:
        continue
    c = d.close.to_numpy(np.float64)
    if len(c) < ctx * k + 100 or (c <= 0).any(): continue
    lc = np.log(c)
    lo = max(ctx * k, len(c) - 1 - nbars)
    ts = np.arange(lo, len(c))
    Q = np.empty((len(ts), 21), np.float32)
    t0 = time.time()
    for i in range(0, len(ts), B):
        idx = ts[i:i + B]
        Z = np.stack([np.diff(lc[t - ctx * k:t + 1:k]) for t in idx]).astype(np.float32)
        with torch.no_grad():
            Q[i:i + len(idx)] = tf.forecast(W, torch.tensor(Z, device="cuda", dtype=torch.float32)).float().cpu().numpy()
    np.savez(o, t=d.timestamp.to_numpy()[ts].astype("U32"), q=Q)
    print(sym, len(ts), f"{time.time()-t0:.1f}s", flush=True)
