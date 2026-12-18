import sys
import numpy as np
from scipy.linalg import lapack
from scipy.sparse.linalg import gmres, LinearOperator

U64 = 2.0**-53

def ir_shift(A, b, sigma=0.0, kmax=100):
    n = len(A); nA = np.linalg.norm(A, np.inf); nb = np.linalg.norm(b, np.inf)
    m = np.mean(np.diag(A))
    c, info = lapack.spotrf((A + sigma*m*np.eye(n)).astype(np.float32), lower=1)
    if info:
        return "fb_info"
    x = lapack.spotrs(c, b.astype(np.float32), lower=1)[0].astype(np.float64)
    prev = np.inf
    for k in range(kmax + 1):
        r = b - A @ x; rn = np.linalg.norm(r, np.inf)
        e = rn / (nA*np.linalg.norm(x, np.inf) + nb)
        if e <= 4*U64:
            return "IR%d" % k
        if k >= 1 and rn/prev >= 0.95:
            return "STAG(k=%d)" % k
        prev = rn
        x = x + lapack.spotrs(c, r.astype(np.float32), lower=1)[0].astype(np.float64)
    return "NO_CONV"

def gmres_ir(A, b, sigmas=(0.0, 1e-7, 1e-6, 1e-5, 1e-4), restart=30, max_outer=10):
    n = len(A); nA = np.linalg.norm(A, np.inf); nb = np.linalg.norm(b, np.inf)
    m = np.mean(np.diag(A)); c = None; used = None
    for s in sigmas:
        c, info = lapack.spotrf((A + s*m*np.eye(n)).astype(np.float32), lower=1)
        if info == 0:
            used = s; break
    else:
        return "fb_info"
    P = LinearOperator((n, n), dtype=np.float64,
        matvec=lambda v: lapack.spotrs(c, v.astype(np.float32), lower=1)[0].astype(np.float64))
    y = P.matvec(b); inner = [0]
    def cb(_): inner[0] += 1
    for k in range(max_outer):
        e = np.linalg.norm(b - A @ y, np.inf) / (nA*np.linalg.norm(y, np.inf) + nb)
        if e <= 4*U64:
            return "OK(out=%d,in=%d) sigma=%.0e" % (k, inner[0], used)
        dl, _ = gmres(A, b - A @ y, M=P, rtol=1e-4, atol=0.0, restart=restart,
                      maxiter=3, callback=cb, callback_type="pr_norm")
        y = y + dl
    return "NO_CONV(in=%d) sigma=%.0e" % (inner[0], used)

def make_few_small(n, kappa, k, rng):
    lam = np.concatenate([rng.uniform(1.0, 4.0, n - k),
                          np.geomspace(4.0/kappa, 1e-2, k)])
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = (Q*lam) @ Q.T
    return (A + A.T) / 2

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    n = 1500
    if mode == "control":
        kappas, s_ir, s_gm = (1e10, 1e12), 1e-7, (1e-7,)
    else:
        kappas, s_ir, s_gm = (1e8, 1e10, 1e12), 0.0, (0.0, 1e-7, 1e-6, 1e-5, 1e-4)
    print("mode=%s  n=%d" % (mode, n))
    print("%3s %7s %4s | %-14s | %s" % ("k", "kappa", "seed", "IR", "GMRES-IR"))
    for k in (5, 50):
        for kap in kappas:
            for seed in range(3):
                rng = np.random.default_rng(100 + seed)
                A = make_few_small(n, kap, k, rng)
                b = A @ rng.standard_normal(n)
                print("%3d %7.0e %4d | %-14s | %s" %
                      (k, kap, seed, ir_shift(A, b, s_ir), gmres_ir(A, b, s_gm)))
