import sys, glob, os, numpy as np, pandas as pd
d, src = sys.argv[1], sys.argv[2]
H = [1, 3, 6, 12, 24]
rows = []
for f in sorted(glob.glob(f"{d}/*.npz")):
    s = os.path.basename(f)[:-4]
    z = np.load(f)
    p = f"{src}/{s}.csv"
    if not os.path.exists(p): continue
    c = pd.read_csv(p, usecols=["timestamp", "close", "high", "low"])
    c["timestamp"] = pd.to_datetime(c.timestamp, utc=True)
    t = pd.to_datetime(z["t"], utc=True)
    q = z["q"].astype(np.float64)
    df = pd.DataFrame({"timestamp": t, "med": q[:, 10], "spread": q[:, 18] - q[:, 2], "skew": (q[:, 18] + q[:, 2] - 2 * q[:, 10]) / np.maximum(q[:, 18] - q[:, 2], 1e-9)})
    df = df.merge(c, on="timestamp")
    lc = np.log(df.close)
    r1 = lc.diff()
    df["vol24"] = r1.rolling(24).std()
    df["vol72"] = r1.rolling(72).std()
    for h in H:
        df[f"fr{h}"] = lc.shift(-h) - lc
    df["frange1"] = np.log(df.high / df.low).shift(-1)
    df["fabs1"] = r1.shift(-1).abs()
    df["fvol6"] = r1[::-1].rolling(6).std()[::-1].shift(-1)
    df["sym"] = s
    rows.append(df.dropna())
a = pd.concat(rows)
print("rows", len(a), "syms", a.sym.nunique())
def ic(x, y):
    return np.corrcoef(x.rank(), y.rank())[0, 1]
def per_sym_ic(col, tgt):
    v = [ic(g[col], g[tgt]) for _, g in a.groupby("sym") if len(g) > 500]
    return np.mean(v), np.mean(np.array(v) > 0)
for h in H:
    m, fr = per_sym_ic("med", f"fr{h}")
    print(f"med IC vs fwd{h}h: mean per-sym {m:+.4f}  frac>0 {fr:.2f}")
for col in ("spread", "vol24", "vol72"):
    for tgt in ("fabs1", "frange1", "fvol6"):
        m, _ = per_sym_ic(col, tgt)
        print(f"{col:7s} -> {tgt:8s} per-sym rank IC {m:+.4f}")
from numpy.linalg import lstsq
for tgt in ("fabs1", "frange1", "fvol6"):
    X = np.column_stack([np.ones(len(a)), np.log(a.vol24 + 1e-9), np.log(a.vol72 + 1e-9)])
    y = np.log(a[tgt] + 1e-6)
    b, *_ = lstsq(X, y, rcond=None); r2a = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    X2 = np.column_stack([X, np.log(a.spread + 1e-9)])
    b2, *_ = lstsq(X2, y, rcond=None); r2b = 1 - ((y - X2 @ b2) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"{tgt}: R2 vol-only {r2a:.4f} -> +ts_spread {r2b:.4f}")
