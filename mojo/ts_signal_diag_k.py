import sys, glob, os, numpy as np, pandas as pd
d, src, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = []
for f in sorted(glob.glob(f"{d}/*.npz")):
    s = os.path.basename(f)[:-4]
    z = np.load(f)
    p = f"{src}/{s}.csv"
    if not os.path.exists(p): continue
    c = pd.read_csv(p, usecols=["timestamp", "close", "high", "low"])
    c["timestamp"] = pd.to_datetime(c.timestamp, utc=True)
    q = z["q"].astype(np.float64)
    df = pd.DataFrame({"timestamp": pd.to_datetime(z["t"], utc=True), "med": q[:, 10], "spread": q[:, 18] - q[:, 2]})
    df = df.merge(c, on="timestamp")
    lc = np.log(df.close); r1 = lc.diff()
    df["vol24"] = r1.rolling(24).std() * np.sqrt(k); df["vol72"] = r1.rolling(72).std() * np.sqrt(k)
    df["fr"] = lc.shift(-k) - lc
    fh = df.high[::-1].rolling(k).max()[::-1].shift(-1); fl = df.low[::-1].rolling(k).min()[::-1].shift(-1)
    df["frange"] = np.log(fh / fl); df["fabs"] = df.fr.abs()
    df["sym"] = s
    rows.append(df.dropna().iloc[::k])
a = pd.concat(rows)
print("k", k, "rows", len(a), "syms", a.sym.nunique())
ic = lambda x, y: np.corrcoef(x.rank(), y.rank())[0, 1]
def psi(col, tgt):
    v = [ic(g[col], g[tgt]) for _, g in a.groupby("sym") if len(g) > 300]
    return np.mean(v), np.mean(np.array(v) > 0)
m, fr = psi("med", "fr"); print(f"med IC vs fwd{k}h: {m:+.4f} frac>0 {fr:.2f}")
for col in ("spread", "vol24", "vol72"):
    for tgt in ("fabs", "frange"):
        print(f"{col:7s}->{tgt:7s} {psi(col, tgt)[0]:+.4f}")
from numpy.linalg import lstsq
for tgt in ("fabs", "frange"):
    X = np.column_stack([np.ones(len(a)), np.log(a.vol24 + 1e-9), np.log(a.vol72 + 1e-9)]); y = np.log(a[tgt] + 1e-6)
    b, *_ = lstsq(X, y, rcond=None); r2a = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    X2 = np.column_stack([X, np.log(a.spread + 1e-9)]); b2, *_ = lstsq(X2, y, rcond=None); r2b = 1 - ((y - X2 @ b2) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"{tgt}: R2 vol-only {r2a:.4f} -> +ts_spread {r2b:.4f}")
