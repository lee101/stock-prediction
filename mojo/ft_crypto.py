import sys, glob, os, time, numpy as np, pandas as pd, torch
sys.path.insert(0, "mojo")
import train_ref as tr
from timestral import TimestralForecaster

src = sys.argv[1]
steps = int(sys.argv[2]); lr = float(sys.argv[3]); B = int(sys.argv[4]); tag = sys.argv[5]
CTX = 512
TRAIN_END = pd.Timestamp("2025-06-01", tz="UTC"); VAL_END = pd.Timestamp("2025-10-01", tz="UTC")
LC, TS = {}, {}
for f in sorted(glob.glob(f"{src}/*.csv")):
    try:
        d = pd.read_csv(f, usecols=["timestamp", "close"])
    except ValueError:
        continue
    c = d.close.to_numpy(np.float64)
    if len(c) < CTX + 2000 or (c <= 0).any() or not np.isfinite(c).all():
        continue
    s = os.path.basename(f)[:-4]
    LC[s] = np.log(c); TS[s] = pd.to_datetime(d.timestamp, utc=True).dt.tz_convert(None).to_numpy("datetime64[ns]")
names = list(LC)
te = np.datetime64(TRAIN_END.tz_convert(None)); ve = np.datetime64(VAL_END.tz_convert(None))
cut = {s: (int(np.searchsorted(TS[s], te)), int(np.searchsorted(TS[s], ve))) for s in names}
print("syms", len(names), flush=True)

def window(s, t):
    lc = LC[s]
    return np.diff(lc[t - CTX:t + 1]), np.diff(lc[t:t + 33])

def batch(rng, lo_fn, hi_fn, n):
    Z = np.zeros((n, CTX), np.float32); Y = np.zeros((n, 32), np.float32); V = np.ones((n, 32), np.float32)
    for i in range(n):
        while True:
            s = names[rng.integers(len(names))]
            lo, hi = lo_fn(s), hi_fn(s)
            if hi - lo > 10: break
        t = int(rng.integers(lo, hi))
        Z[i], Y[i] = window(s, t)
    return torch.tensor(Z, device="cuda"), torch.tensor(Y, device="cuda"), torch.tensor(V, device="cuda")

fc = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cuda", per_shot_horizon_patches=1)
P = tr.build_params(fc.model); del fc
for v in P.values(): v.requires_grad_(True)
opt = torch.optim.AdamW(P.values(), lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
rng = np.random.default_rng(0)
trlo = lambda s: CTX; trhi = lambda s: cut[s][0] - 33
valo = lambda s: cut[s][0] + 33; vahi = lambda s: cut[s][1] - 33

def val_loss():
    r = np.random.default_rng(7); tot = 0
    with torch.no_grad():
        for _ in range(8):
            Z, Y, V = batch(r, valo, vahi, 64)
            tot += tr.forward_loss(P, Z, Y, V, torch.bfloat16)[0].item()
    return tot / 8

def xs_ic():
    r = np.random.default_rng(3); rows = []
    with torch.no_grad():
        for s in names:
            lo = cut[s][1]; hi = len(LC[s]) - 33
            ts_ = np.arange(lo, hi, 12)
            if len(ts_) < 5: continue
            ts_ = ts_[r.permutation(len(ts_))[:60]]
            Z = torch.tensor(np.stack([window(s, t)[0] for t in ts_]).astype(np.float32), device="cuda")
            Y = torch.tensor(np.stack([window(s, t)[1] for t in ts_]).astype(np.float32), device="cuda")
            q = tr.forward_loss(P, Z, Y, torch.ones_like(Y), torch.bfloat16)[1]
            m1 = q[:, 0, 10].cpu().numpy(); m4 = q[:, :4, 10].sum(1).cpu().numpy()
            sp = (q[:, 0, 18] - q[:, 0, 2]).cpu().numpy()
            y1 = Y[:, 0].cpu().numpy(); y4 = Y[:, :4].sum(1).cpu().numpy()
            for j, t in enumerate(ts_):
                rows.append((TS[s][t], m1[j], m4[j], sp[j], y1[j], y4[j]))
    d = pd.DataFrame(rows, columns=["t", "m1", "m4", "sp", "y1", "y4"])
    d["day"] = d.t.astype("datetime64[D]")
    out = {}
    for a, b in (("m1", "y1"), ("m4", "y4")):
        ic = d.groupby("day").apply(lambda g: g[a].corr(g[b], method="spearman") if len(g) > 20 else np.nan).dropna()
        out[a] = (ic.mean(), ic.mean() / (ic.std() / np.sqrt(len(ic))), len(ic))
    return out

print("step 0 val", val_loss(), "xsIC", xs_ic(), flush=True)
t0 = time.time()
for st in range(1, steps + 1):
    Z, Y, V = batch(rng, trlo, trhi, B)
    cur = lr * min(1, st / 50) * (0.5 * (1 + np.cos(np.pi * st / steps)))
    for g in opt.param_groups: g["lr"] = cur
    loss, _ = tr.forward_loss(P, Z, Y, V, torch.bfloat16)
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(list(P.values()), 1.0)
    opt.step()
    if st % 50 == 0: print(st, f"train {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
    if st % 250 == 0 or st == steps:
        print(st, "val", val_loss(), "xsIC", xs_ic(), flush=True)
torch.save({k: v.detach().cpu() for k, v in P.items()}, f"ft_{tag}.pt")
