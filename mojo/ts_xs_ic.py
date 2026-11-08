import sys, glob, os, numpy as np, pandas as pd
d, src, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = []
for f in sorted(glob.glob(f"{d}/*.npz")):
    s = os.path.basename(f)[:-4]; z = np.load(f); p = f"{src}/{s}.csv"
    if not os.path.exists(p): continue
    c = pd.read_csv(p, usecols=["timestamp", "close"]); c["timestamp"] = pd.to_datetime(c.timestamp, utc=True)
    q = z["q"].astype(np.float64)
    df = pd.DataFrame({"timestamp": pd.to_datetime(z["t"], utc=True), "med": q[:, 10], "spread": q[:, 18] - q[:, 2]}).merge(c, on="timestamp")
    lc = np.log(df.close); df["fr"] = lc.shift(-k) - lc; df["past"] = lc - lc.shift(k)
    df["sym"] = s; rows.append(df.dropna())
a = pd.concat(rows)
a = a[a.timestamp.dt.hour == 0]
a = a[a.timestamp.dt.dayofweek.isin(range(7))]
if k > 1: a = a[(a.timestamp.dt.dayofyear % max(1, k // 24)) == 0]
def xs(col):
    out = {}
    for t, g in a.groupby("timestamp"):
        if len(g) >= 20: out[t] = g[col].rank().corr(g.fr.rank())
    return pd.Series(out)
for col in ("med", "past"):
    s = xs(col); q = s.groupby(s.index.to_period("Q")).mean()
    print(f"k={k} xs-IC {col}: mean {s.mean():+.4f} t={s.mean()/(s.std()/np.sqrt(len(s))):+.2f} days={len(s)}  by-quarter: " + " ".join(f"{v:+.3f}" for v in q.values))
a["m_rel"] = a.med - a.groupby("timestamp").med.transform("mean")
