"""b9.py - Phase 3 B wave 9: world models B (physics, latent, video prediction), first-pass check (S).

    python p3/b9.py --model interaction_net
All data are generated here with a fixed seed (777, the same for every model seed), as wm.py.
Physics (interaction_net, npe): 6 balls in a 2D box, elastic ball-ball and wall collisions, states (x, v);
  metric 20-step roll-out position RMSE; reference constant velocity.
dpi_net: wm.py mass-spring cloth, but the graph is rebuilt each step from particle distances (radius 0.15);
  metric 20-step roll-out RMSE; reference constant velocity.
lnn: wm.py 2-link arm without torque (double pendulum); metric test acceleration MSE; reference ridge regression on
  [q, qd, sin q, cos q, products].
cswm: wm.py actuated point-mass renders; metric test Hits@1 of the 1-step latent prediction among the batch (100);
  reference Hits@1 of "no change" (z_t used as the prediction).
Video prediction (svg, savp, fitvid, predrnn_pp, mcvd): wm.py bouncing balls (32 px, grey), 2 context frames ->
  5 predicted frames; metric 5-step pixel MSE; reference copying the last context frame.
Pass: training loss decreased and the metric better than the reference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import finish, loss_decreased, make_run, seed  # noqa: E402
from wm import arm_dynamics, balls_video, cloth_sim, mlp, pointmass  # noqa: E402

NOTES = {
    "interaction_net": "Interaction Networks (Battaglia et al. 2016): relation MLP on all ordered object pairs "
                       "(relative position, velocities), summed effects + object MLP -> velocity change; "
                       "one-step training with noise 0.01",
    "npe": "Neural Physics Engine (Chang et al. 2017): pairwise encoder applied only to neighbours within 4 radii, "
           "summed, decoder with the focus object's state -> next velocity; one-step training",
    "dpi_net": "DPI-Net (Li et al. 2019) reduced: particles, dynamic radius graph (0.15) rebuilt every step, "
               "3-step multi-step propagation with residual node/edge MLPs; no hierarchy (cloth is small)",
    "lnn": "Lagrangian Neural Networks (Cranmer et al. 2020): MLP L(q, qd) (softplus), accelerations from the "
           "Euler-Lagrange equation (Hessian w.r.t. qd solved by autograd); loss = acceleration MSE",
    "cswm": "C-SWM (Kipf et al. 2020): CNN object extractor (K 3 slots), object encoder MLP, action-conditioned "
            "GNN transition, contrastive hinge loss (margin 1, negatives = shuffled states)",
    "svg": "SVG-LP (Denton & Fergus 2018): conv encoder / decoder with skips from the last context frame, LSTM "
           "predictor, learned LSTM prior and posterior (z 16), beta 1e-4; test: samples from the prior",
    "savp": "SAVP (Lee et al. 2018) reduced: SVG-LP generator + a frame discriminator (GAN loss 0.01) on the "
            "predicted frames; VAE and GAN branches share the generator",
    "fitvid": "FitVid (Babaeizadeh et al. 2021) reduced: SVG-style variational predictor with a larger residual "
              "encoder / decoder (no skips), fixed N(0, 1) prior, beta 1e-4, strong augmentation off (Workshop)",
    "predrnn_pp": "PredRNN++ (Wang et al. 2018) reduced: 3 stacked convolutional LSTM cells with a zigzag spatial "
                  "memory and a gradient highway unit after the first layer; MSE",
    "mcvd": "MCVD (Voleti et al. 2022): conditional DDPM (100 steps, linear betas) predicting the next frame from 2 "
            "previous frames (concatenated), small U-Net; autoregressive 5-frame roll-out with DDIM 20 steps",
}
VID = ("svg", "savp", "fitvid", "predrnn_pp", "mcvd")


def logger(run):
    def lg(step, loss, **kw):
        if step % 25 == 0:
            run.log(step, loss=float(loss), **kw)
    return lg


# ================================================================== balls physics
def balls_states(rng, n, T, k=6, B=1.0, r=0.05):
    out = np.zeros((n, T, k, 4), np.float32)
    for i in range(n):
        p = rng.uniform(r, B - r, (k, 2))
        v = rng.normal(0, 0.02, (k, 2))
        for t in range(T):
            out[i, t, :, :2], out[i, t, :, 2:] = p, v
            p = p + v
            for d in range(2):
                hit = (p[:, d] < r) | (p[:, d] > B - r)
                v[hit, d] *= -1
                p[:, d] = np.clip(p[:, d], r, B - r)
            for a in range(k):
                for b in range(a + 1, k):
                    dd = p[a] - p[b]
                    dist = np.linalg.norm(dd)
                    if dist < 2 * r and dist > 1e-9:
                        nrm = dd / dist
                        rel = np.dot(v[a] - v[b], nrm)
                        if rel < 0:
                            v[a] -= rel * nrm
                            v[b] += rel * nrm
    return out


class PairNet(nn.Module):
    def __init__(self, h=128, radius=None):
        super().__init__()
        self.radius = radius
        self.rel = mlp(2 + 1 + 4, h, h)
        self.obj = mlp(4 + h, h, 2)

    def forward(self, s):                                     # s [B, K, 4] -> dv [B, K, 2] (scaled)
        B, K, _ = s.shape
        d = s[:, None, :, :2] - s[:, :, None, :2]              # [B, K(recv), K(send), 2]
        dist = d.norm(dim=3, keepdim=True)
        vv = torch.cat([s[:, :, None, 2:].expand(-1, -1, K, -1), s[:, None, :, 2:].expand(-1, K, -1, -1)], 3)
        e = self.rel(torch.cat([d * 10, dist * 10, vv * 50], 3))
        mask = 1 - torch.eye(K, device=s.device)[None, :, :, None]
        if self.radius is not None:
            mask = mask * (dist < self.radius).float()
        agg = (e * mask).sum(2)
        return self.obj(torch.cat([s[..., 2:] * 50, s[..., :2] * 10, agg], 2))


def run_balls(m, a, run, dev, rng, drng):
    tr = torch.from_numpy(balls_states(drng, 300, 60)).to(dev)
    te = torch.from_numpy(balls_states(drng, 50, 60)).to(dev)
    dv = tr[:, 1:, :, 2:] - tr[:, :-1, :, 2:]
    sc = dv.std() + 1e-8
    net = PairNet(radius=0.2 if m == "npe" else None).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        b = torch.from_numpy(rng.choice(len(tr), a.bs)).to(dev)
        t = torch.from_numpy(rng.integers(0, tr.shape[1] - 1, a.bs)).to(dev)
        s0, s1 = tr[b, t], tr[b, t + 1]
        s0n = s0 + torch.cat([torch.randn_like(s0[..., :2]) * 0.002, torch.zeros_like(s0[..., 2:])], 2) \
            if m == "interaction_net" else s0
        loss = F.mse_loss(net(s0n), (s1[..., 2:] - s0[..., 2:]) / sc)
        opt.zero_grad()
        loss.backward()
        opt.step()
        lg(step, loss)
        if run.out_of_time():
            break
    with torch.no_grad():
        s = te[:, 10].clone()
        cv = te[:, 10].clone()
        err, err_cv = [], []
        for k in range(20):
            v = s[..., 2:] + net(s) * sc
            p = (s[..., :2] + v).clamp(0.05, 0.95)
            s = torch.cat([p, v], 2)
            cv = torch.cat([cv[..., :2] + cv[..., 2:], cv[..., 2:]], 2)
            gt = te[:, 11 + k, :, :2]
            err.append(((p - gt) ** 2).sum(2).mean().sqrt().item())
            err_cv.append(((cv[..., :2] - gt) ** 2).sum(2).mean().sqrt().item())
    return float(np.mean(err)), float(np.mean(err_cv)), "20-step roll-out position RMSE (box 1 x 1)", \
        "; 300 train / 50 test trajectories, 6 balls"


# ================================================================== DPI-Net on cloth
def run_dpi(a, run, dev, rng, drng):
    tr, _, pinned = cloth_sim(drng, 40)
    te, _, _ = cloth_sim(drng, 10)
    pin = torch.from_numpy(pinned).to(dev)
    X, Y = torch.from_numpy(tr).to(dev), torch.from_numpy(te).to(dev)
    acc_all = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    a_sd = acc_all.std() + 1e-8
    h = 128
    ne, ee = mlp(3, h, h).to(dev), mlp(3, h, h).to(dev)
    edge = nn.ModuleList([mlp(3 * h, h, h) for _ in range(3)]).to(dev)
    node = nn.ModuleList([mlp(2 * h, h, h) for _ in range(3)]).to(dev)
    dec = mlp(h, h, 2).to(dev)
    mods = nn.ModuleList([ne, ee, edge, node, dec])

    def f(x, v):
        Bn, N, _ = x.shape
        d = x[:, None] - x[:, :, None]                               # [B, recv, send, 2]
        dist = d.norm(dim=3, keepdim=True)
        mask = ((dist < 0.15) & (dist > 0)).float()
        hn = ne(torch.cat([v * 100, pin[None, :, None].float().expand(Bn, -1, 1)], 2))
        he = ee(torch.cat([d * 10, dist * 10], 3))
        for fe, fn in zip(edge, node):
            he = he + fe(torch.cat([he, hn[:, :, None].expand(-1, -1, N, -1), hn[:, None].expand(-1, N, -1, -1)], 3))
            hn = hn + fn(torch.cat([hn, (he * mask).sum(2)], 2))
        return dec(hn)
    opt = torch.optim.Adam(mods.parameters(), 1e-3)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        b = torch.from_numpy(rng.choice(len(X), 16)).to(dev)
        t = torch.from_numpy(rng.integers(1, X.shape[1] - 1, 16)).to(dev)
        x0, x1, x2 = X[b, t - 1], X[b, t], X[b, t + 1]
        x1n = x1 + torch.randn_like(x1) * 0.003 * (~pin)[None, :, None]
        target = (x2 - 2 * x1n + x0) / a_sd
        loss = (((f(x1n, x1n - x0) - target) ** 2).sum(2) * (~pin)[None]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        lg(step, loss)
        if run.out_of_time():
            break
    with torch.no_grad():
        x0, x1 = Y[:, 9], Y[:, 10]
        c0, c1 = x0.clone(), x1.clone()
        err, err_cv = [], []
        for k in range(20):
            x2 = 2 * x1 - x0 + f(x1, x1 - x0) * a_sd * (~pin)[None, :, None]
            x0, x1 = x1, x2
            c0, c1 = c1, 2 * c1 - c0
            gt = Y[:, 11 + k]
            err.append(((x1 - gt) ** 2).sum(2).mean().sqrt().item())
            err_cv.append(((c1 - gt) ** 2).sum(2).mean().sqrt().item())
    return float(np.mean(err)), float(np.mean(err_cv)), "20-step roll-out position RMSE", \
        "; 40 train / 10 test cloth trajectories, 64 particles"


# ================================================================== LNN
def pend_data(rng, n_traj, T=200, dt=0.01):
    X, Y = [], []
    for _ in range(n_traj):
        q, qd = rng.uniform(-np.pi, np.pi, 2), rng.normal(0, 1, 2)
        for _ in range(T):
            qdd = arm_dynamics(q, qd, np.zeros(2))
            X.append(np.concatenate([q, qd]))
            Y.append(qdd)
            qd = np.clip(qd + qdd * dt, -10, 10)
            q = q + qd * dt
    return np.array(X, np.float32), np.array(Y, np.float32)


def run_lnn(a, run, dev, rng, drng):
    Xtr, Ytr = pend_data(drng, 60)
    Xte, Yte = pend_data(drng, 15)

    def feat(X):
        q, qd = X[:, :2], X[:, 2:]
        return np.concatenate([X, np.sin(q), np.cos(q), np.sin(q[:, :1] - q[:, 1:]), np.cos(q[:, :1] - q[:, 1:]),
                               qd ** 2, qd[:, :1] * qd[:, 1:], np.sin(q[:, 1:]) * qd ** 2], 1)
    A, B = feat(Xtr), feat(Xte)
    mu, sd = A.mean(0), A.std(0) + 1e-6
    Aw = np.c_[(A - mu) / sd, np.ones(len(A))]
    w = np.linalg.solve(Aw.T @ Aw + 1e-3 * np.eye(Aw.shape[1]), Aw.T @ Ytr)
    ref = float(((np.c_[(B - mu) / sd, np.ones(len(B))] @ w - Yte) ** 2).mean())
    L = nn.Sequential(nn.Linear(6, 256), nn.Softplus(), nn.Linear(256, 256), nn.Softplus(), nn.Linear(256, 1)).to(dev)

    def qdd(x):
        x = x.clone().requires_grad_(True)
        q, qd = x[:, :2], x[:, 2:]
        inp = torch.cat([torch.sin(q), torch.cos(q), qd], 1)
        Lv = L(inp).sum()
        g = torch.autograd.grad(Lv, x, create_graph=True)[0]
        dLdq, dLdqd = g[:, :2], g[:, 2:]
        H = torch.stack([torch.autograd.grad(dLdqd[:, i].sum(), x, create_graph=True)[0] for i in range(2)], 1)
        Hqdqd, Hqdq = H[:, :, 2:], H[:, :, :2]
        rhs = dLdq - (Hqdq @ qd[..., None])[..., 0]
        Hreg = Hqdqd + 1e-3 * torch.eye(2, device=x.device)
        return torch.linalg.solve(Hreg, rhs[..., None])[..., 0]
    opt = torch.optim.Adam(L.parameters(), 1e-3)
    xt, yt = torch.from_numpy(Xtr).to(dev), torch.from_numpy(Ytr).to(dev)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        i = torch.from_numpy(rng.choice(len(xt), 256)).to(dev)
        loss = F.mse_loss(qdd(xt[i]), yt[i])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(L.parameters(), 10.0)
        opt.step()
        lg(step, loss)
        if run.out_of_time():
            break
    xe = torch.from_numpy(Xte).to(dev)
    pred = torch.cat([qdd(xe[j:j + 1024]).detach() for j in range(0, len(xe), 1024)])
    val = float(((pred.cpu().numpy() - Yte) ** 2).mean())
    return val, ref, "test acceleration MSE (rad/s^2)^2", f"; {len(Xtr)} train / {len(Xte)} test states; " \
                                                         "reference = ridge regression on trigonometric features"


# ================================================================== C-SWM
def run_cswm(a, run, dev, rng, drng):
    imgs, acts = pointmass(drng, 800, 12)
    ti, ta = pointmass(drng, 100, 12)
    I, A = torch.from_numpy(imgs).to(dev), torch.from_numpy(acts).to(dev)
    K, D = 3, 16
    ext = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
                        nn.Conv2d(32, K, 3, 1, 1), nn.Sigmoid()).to(dev)
    oenc = mlp(16 * 16, 128, D).to(dev)
    edge_f, node_f = mlp(2 * D, 128, 128).to(dev), mlp(D + 2 + 128, 128, D).to(dev)
    mods = nn.ModuleList([ext, oenc, edge_f, node_f])

    def enc(x):
        return oenc(ext(x).flatten(2))                              # [B, K, D]

    def trans(z, act):
        e = edge_f(torch.cat([z[:, :, None].expand(-1, -1, K, -1), z[:, None].expand(-1, K, -1, -1)], 3))
        e = e * (1 - torch.eye(K, device=z.device))[None, :, :, None]
        return z + node_f(torch.cat([z, act[:, None].expand(-1, K, -1), e.sum(2)], 2))
    opt = torch.optim.Adam(mods.parameters(), 5e-4)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        i = torch.from_numpy(rng.choice(len(I), 128)).to(dev)
        t = int(rng.integers(0, 11))
        z0, z1 = enc(I[i, t]), enc(I[i, t + 1])
        zn = z0[torch.randperm(len(z0), device=dev)]
        pos = ((trans(z0, A[i, t]) - z1) ** 2).sum((1, 2)) / 2
        neg = F.relu(1.0 - ((zn - z1) ** 2).sum((1, 2)) / 2)
        loss = (pos + neg).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        lg(step, loss)
        if run.out_of_time():
            break
    mods.eval()
    with torch.no_grad():
        TI, TA = torch.from_numpy(ti).to(dev), torch.from_numpy(ta).to(dev)
        hits, hits0 = [], []
        for t in range(11):
            z0, z1 = enc(TI[:, t]).flatten(1), enc(TI[:, t + 1]).flatten(1)
            zp = trans(enc(TI[:, t]), TA[:, t]).flatten(1)
            tgt = torch.arange(len(z1), device=dev)
            hits.append((torch.cdist(zp, z1).argmin(1) == tgt).float().mean().item())
            hits0.append((torch.cdist(z0, z1).argmin(1) == tgt).float().mean().item())
    return float(np.mean(hits)), float(np.mean(hits0)), "test Hits@1 (1-step, 100 candidates)", \
        "; 800 train / 100 test sequences of 12 frames, point mass with actions"


# ================================================================== video prediction
class Enc(nn.Module):
    def __init__(self, d=128, big=False):
        super().__init__()
        c = 64 if big else 32
        self.c1 = nn.Sequential(nn.Conv2d(1, c, 4, 2, 1), nn.LeakyReLU(0.2))                       # 16
        self.c2 = nn.Sequential(nn.Conv2d(c, 2 * c, 4, 2, 1), nn.GroupNorm(8, 2 * c), nn.LeakyReLU(0.2))  # 8
        self.c3 = nn.Sequential(nn.Conv2d(2 * c, 2 * c, 3, 1, 1), nn.GroupNorm(8, 2 * c), nn.LeakyReLU(0.2)) \
            if big else nn.Identity()
        self.o = nn.Sequential(nn.Conv2d(2 * c, d, 8), nn.Flatten())

    def forward(self, x):
        h1 = self.c1(x)
        h2 = self.c3(self.c2(h1))
        return self.o(h2), (h1, h2)


class Dec(nn.Module):
    def __init__(self, d=128, skip=True, big=False):
        super().__init__()
        c = 64 if big else 32
        self.skip = skip
        k = 2 if skip else 1
        self.u0 = nn.Sequential(nn.ConvTranspose2d(d, 2 * c, 8), nn.GroupNorm(8, 2 * c), nn.LeakyReLU(0.2))
        self.u1 = nn.Sequential(nn.ConvTranspose2d(2 * c * k, c, 4, 2, 1), nn.GroupNorm(8, c), nn.LeakyReLU(0.2))
        self.u2 = nn.ConvTranspose2d(c * k, 1, 4, 2, 1)

    def forward(self, h, sk):
        x = self.u0(h[..., None, None])
        x = self.u1(torch.cat([x, sk[1]], 1) if self.skip else x)
        return torch.sigmoid(self.u2(torch.cat([x, sk[0]], 1) if self.skip else x))


class Gauss(nn.Module):
    def __init__(self, i, o, h=128):
        super().__init__()
        self.cell = nn.LSTMCell(i, h)
        self.out = nn.Linear(h, 2 * o)

    def forward(self, x, st):
        h, c = self.cell(x, st)
        mu, lv = self.out(h).chunk(2, 1)
        return mu, lv, (h, c)


class ConvLSTM(nn.Module):
    def __init__(self, i, h):
        super().__init__()
        self.h = h
        self.g = nn.Conv2d(i + 2 * h, 5 * h, 3, 1, 1)
        self.o = nn.Conv2d(2 * h, h, 1)

    def forward(self, x, H, C, M):
        z = self.g(torch.cat([x, H, M], 1))
        i, f, g, o, mg = z.chunk(5, 1)
        C = torch.sigmoid(f) * C + torch.sigmoid(i) * torch.tanh(g)
        M = torch.sigmoid(mg) * M + (1 - torch.sigmoid(mg)) * torch.tanh(g)          # zigzag spatial memory
        H = torch.sigmoid(o) * torch.tanh(self.o(torch.cat([C, M], 1)))
        return H, C, M


def video_data(drng, dev):
    tr = torch.from_numpy(balls_video(drng, 1200, 7)).to(dev).mean(2, keepdim=True)
    te = torch.from_numpy(balls_video(drng, 128, 7)).to(dev).mean(2, keepdim=True)
    return tr, te


def run_video(m, a, run, dev, rng, drng):
    tr, te = video_data(drng, dev)
    T0, T1 = 2, 5
    lg = logger(run)
    step = 0
    if m in ("svg", "savp", "fitvid"):
        big = m == "fitvid"
        zd, d = 16, 128
        enc, dec = Enc(d, big).to(dev), Dec(d, skip=not big, big=big).to(dev)
        pred = Gauss(d + zd, d, 256).to(dev)
        post = Gauss(d, zd).to(dev)
        prior = Gauss(d, zd).to(dev) if m != "fitvid" else None
        mods = nn.ModuleList([x for x in (enc, dec, pred, post, prior) if x is not None])
        opt = torch.optim.Adam(mods.parameters(), 2e-4 if m != "savp" else 1e-4)
        if m == "savp":
            disc = nn.Sequential(nn.Conv2d(2, 32, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(32, 64, 4, 2, 1),
                                 nn.LeakyReLU(0.2), nn.Conv2d(64, 1, 8)).to(dev)
            od = torch.optim.Adam(disc.parameters(), 1e-4, betas=(0.5, 0.999))

        def rollout(v, use_post, n_pred):
            B = len(v)
            sp = sq = sr = None
            outs, kl = [], 0
            h_prev, sk = enc(v[:, 0])
            for t in range(1, T0 + n_pred):
                h_t, _ = enc(v[:, t]) if t < v.shape[1] else (None, None)
                if t < T0:
                    _, sk = enc(v[:, t - 1])
                if use_post:
                    mu, lv, sq = post(h_t, sq)
                    z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
                    if prior is not None:
                        mp, lp, sr = prior(h_prev, sr)
                    else:
                        mp, lp = torch.zeros_like(mu), torch.zeros_like(lv)
                    kl = kl + 0.5 * (lp - lv + ((lv.exp() + (mu - mp) ** 2) / lp.exp()) - 1).sum(1).mean()
                else:
                    if prior is not None:
                        mp, lp, sr = prior(h_prev, sr)
                        z = mp + torch.randn_like(mp) * (0.5 * lp).exp()
                    else:
                        z = torch.randn(B, zd, device=dev)
                hp, _, sp = pred(torch.cat([h_prev, z], 1), sp)
                x_hat = dec(hp, sk)
                if t >= T0:
                    outs.append(x_hat)
                h_prev = h_t if (use_post or t < T0) else enc(x_hat)[0]
            return torch.stack(outs, 1), kl
        for step in range(a.steps):
            v = tr[torch.from_numpy(rng.choice(len(tr), a.bs)).to(dev)]
            out, kl = rollout(v, True, T1)
            rec = F.mse_loss(out, v[:, T0:T0 + T1])
            loss = rec + 1e-4 * kl / (32 * 32)
            if m == "savp":
                fake = torch.cat([v[:, T0 - 1:T0 - 1 + T1], out], 2).flatten(0, 1)
                real = torch.cat([v[:, T0 - 1:T0 - 1 + T1], v[:, T0:T0 + T1]], 2).flatten(0, 1)
                dl = F.softplus(-disc(real)).mean() + F.softplus(disc(fake.detach())).mean()
                od.zero_grad()
                dl.backward()
                od.step()
                loss = loss + 0.01 * F.softplus(-disc(fake)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(mods.parameters(), 5.0)
            opt.step()
            lg(step, rec)
            if run.out_of_time():
                break
        mods.eval()
        with torch.no_grad():
            out, _ = rollout(te[:, :T0], False, T1)
    elif m == "predrnn_pp":
        h = 32
        cells = nn.ModuleList([ConvLSTM(1 if k == 0 else h, h) for k in range(3)]).to(dev)
        ghu = nn.Conv2d(2 * h, 2 * h, 3, 1, 1).to(dev)
        head = nn.Conv2d(h, 1, 1).to(dev)
        mods = nn.ModuleList([cells, ghu, head])
        opt = torch.optim.Adam(mods.parameters(), 1e-3)

        def rollout(v, teacher):
            B = len(v)
            H = [torch.zeros(B, h, 32, 32, device=dev) for _ in range(3)]
            C = [torch.zeros_like(H[0]) for _ in range(3)]
            M, Z = torch.zeros_like(H[0]), torch.zeros_like(H[0])
            outs, x = [], v[:, 0]
            for t in range(T0 + T1 - 1):
                if t < T0 or teacher:
                    x = v[:, t]
                for k in range(3):
                    H[k], C[k], M = cells[k](x if k == 0 else H[k - 1], H[k], C[k], M)
                    if k == 0:                                         # gradient highway unit
                        pg, sg = ghu(torch.cat([H[0], Z], 1)).chunk(2, 1)
                        s_ = torch.sigmoid(sg)
                        Z = s_ * torch.tanh(pg) + (1 - s_) * Z
                        H[0] = Z
                x = torch.sigmoid(head(H[2]))
                if t >= T0 - 1:
                    outs.append(x)
            return torch.stack(outs, 1)
        for step in range(a.steps):
            v = tr[torch.from_numpy(rng.choice(len(tr), a.bs)).to(dev)]
            tf = rng.random() < max(0.0, 1 - step / (0.5 * a.steps))           # scheduled sampling
            loss = F.mse_loss(rollout(v, tf), v[:, T0:T0 + T1])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(mods.parameters(), 5.0)
            opt.step()
            lg(step, loss)
            if run.out_of_time():
                break
        mods.eval()
        with torch.no_grad():
            out = rollout(te, False)
    else:                                                                     # mcvd
        Tn = 100
        betas = torch.linspace(1e-4, 0.02, Tn, device=dev)
        abar = torch.cumprod(1 - betas, 0)
        c = 64
        cbr = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU())  # noqa: E731
        temb = nn.Sequential(nn.Linear(1, c), nn.SiLU(), nn.Linear(c, c)).to(dev)
        d1, d2 = cbr(3, c).to(dev), cbr(c, 2 * c).to(dev)
        mid = cbr(2 * c, 2 * c).to(dev)
        u1, u2 = cbr(4 * c, c).to(dev), cbr(2 * c, c).to(dev)
        outc = nn.Conv2d(c, 1, 1).to(dev)
        mods = nn.ModuleList([temb, d1, d2, mid, u1, u2, outc])

        def unet(x, t):
            e = temb(t[:, None].float() / Tn)[..., None, None]
            h1 = d1(x) + e
            h2 = d2(F.avg_pool2d(h1, 2))
            h3 = mid(h2)
            u = u1(torch.cat([h3, h2], 1))
            u = u2(torch.cat([F.interpolate(u, scale_factor=2), h1], 1))
            return outc(u)
        opt = torch.optim.Adam(mods.parameters(), 2e-4)
        for step in range(a.steps):
            v = tr[torch.from_numpy(rng.choice(len(tr), a.bs)).to(dev)] * 2 - 1
            t0 = int(rng.integers(T0, v.shape[1]))
            x0, cond = v[:, t0], v[:, t0 - 2:t0].flatten(1, 2)
            t = torch.randint(0, Tn, (len(v),), device=dev)
            n = torch.randn_like(x0)
            ab = abar[t][:, None, None, None]
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * n
            loss = F.mse_loss(unet(torch.cat([xt, cond], 1), t), n)
            opt.zero_grad()
            loss.backward()
            opt.step()
            lg(step, loss)
            if run.out_of_time():
                break
        mods.eval()
        with torch.no_grad():
            frames = list((te[:, :T0] * 2 - 1).unbind(1))
            ts = torch.linspace(Tn - 1, 0, 20, device=dev).long()
            for _ in range(T1):
                cond = torch.cat(frames[-2:], 1)
                x = torch.randn_like(frames[0])
                for k in range(len(ts)):
                    t = ts[k].expand(len(x))
                    eps = unet(torch.cat([x, cond], 1), t)
                    ab = abar[ts[k]]
                    x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
                    if k + 1 < len(ts):
                        abn = abar[ts[k + 1]]
                        x = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
                    else:
                        x = x0
                frames.append(x)
            out = (torch.stack(frames[T0:], 1) + 1) / 2
    gt = te[:, T0:T0 + T1]
    val = float(((out - gt) ** 2).mean())
    ref = float(((te[:, T0 - 1:T0].expand_as(gt) - gt) ** 2).mean())
    return val, ref, "5-step pixel MSE (32 x 32 grey, [0, 1])", "; 1200 train / 128 test videos of 3 bouncing balls"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    drng = np.random.default_rng(777)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(f"wmb_{m}", "WM_B", "S-train", a.max_min)
    if m in ("interaction_net", "npe"):
        val, ref, metric, extra = run_balls(m, a, run, dev, rng, drng)
    elif m == "dpi_net":
        val, ref, metric, extra = run_dpi(a, run, dev, rng, drng)
    elif m == "lnn":
        val, ref, metric, extra = run_lnn(a, run, dev, rng, drng)
    elif m == "cswm":
        val, ref, metric, extra = run_cswm(a, run, dev, rng, drng)
    else:
        val, ref, metric, extra = run_video(m, a, run, dev, rng, drng)
    better = val > ref if m == "cswm" else val < ref
    conv = loss_decreased(run)
    ok = conv and better and np.isfinite(val)
    reason = "converged, better than the reference" if ok else ("no loss decrease" if not conv else
                                                                "not better than the reference")
    finish(run, "pass" if ok else "fail", reason, metric, val, ref, NOTES[m] + extra + f"; {a.steps} max steps")


if __name__ == "__main__":
    main()
