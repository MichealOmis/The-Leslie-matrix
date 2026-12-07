"""Extra analyses: matrix R0, NDHS 2023-24 fertility scenarios, Horiuchi-type
line-integral LTRE by age (2003 vs 2023). Imports model functions from leslie_nigeria."""
import sys, json, runpy
import numpy as np
DATA, OUT = sys.argv[1], sys.argv[2]
sys.argv = ["x", DATA, OUT]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "leslie_nigeria.py"))
leslie, eig_analysis, single_year_inputs, life_table, grouped = g["leslie"], g["eig_analysis"], g["single_year_inputs"], g["life_table"], g["grouped"]
pop_weights, sr_all, K_REP = g["pop_weights"], g["sr_all"], g["K_REP"]
res = {}
# matrix-based R0 (sum over fertility of F_j * l_j)
A = leslie(2023)
l = np.cumprod(np.r_[1.0, np.diag(A, -1)])
R0m = (A[0] * l).sum()
res["R0_matrix"] = R0m; res["phi_star_check"] = 1 / R0m

# NDHS 2023-24 ASFR scenarios (Table 3, KIR): per 1000 women, ages 15-19..45-49
ndhs = {"total": [77, 209, 233, 209, 134, 72, 24],
        "urban": [36, 158, 213, 196, 115, 49, 14],
        "rural": [114, 251, 250, 221, 154, 97, 34]}
m, _ = single_year_inputs(2023)
lt_l, L = life_table(m)
nL = np.array([L[x:x+5].sum() for x in range(0, 85, 5)] + [L[85:].sum()])
P = nL[1:-1] / nL[:-2]
ffab = 1 / (1 + float(sr_all[sr_all.year == 2023].srb.iloc[0]))
c = ffab * nL[0] / 2
def lam_from_asfr(asfr_groups):  # asfr per woman for classes 0..10
    Ak = np.zeros((K_REP, K_REP))
    mm = np.r_[asfr_groups, 0.0]
    for i in range(K_REP):
        Ak[0, i] = c * (mm[i] + P[i] * mm[i+1])
        if i < K_REP - 1: Ak[i+1, i] = P[i]
    out = eig_analysis(Ak)
    lr = np.cumprod(np.r_[1.0, np.diag(Ak, -1)])
    return out[0], (Ak[0] * lr).sum(), out[2]
for k, v in ndhs.items():
    mm = np.zeros(K_REP); mm[3:10] = np.array(v) / 1000
    lam, R0, w = lam_from_asfr(mm)
    res[f"ndhs_{k}"] = dict(lam=lam, r=np.log(lam)/5, R0=R0, tfr=5*sum(v)/1000)

# Line-integral (Horiuchi et al. 2008) decomposition of lambda(2023)-lambda(2003)
Y0, Y1 = 2003, 2023
def params(y):
    m, f = single_year_inputs(y)
    _, Lx = life_table(m)
    _, nm, _ = grouped(Lx, f, pop_weights(y))
    return np.r_[nm[:K_REP], m, 1/(1+float(sr_all[sr_all.year == y].srb.iloc[0]))]
def lam_params(p):
    nm = p[:K_REP]; m = p[K_REP:K_REP+101]; ff = p[-1]
    _, Lx = life_table(m)
    nLx = np.array([Lx[x:x+5].sum() for x in range(0, 85, 5)] + [Lx[85:].sum()])
    Pp = nLx[1:-1] / nLx[:-2]; cc = ff * nLx[0] / 2
    mm = np.r_[nm, 0.0]
    Ak = np.zeros((K_REP, K_REP))
    for i in range(K_REP):
        Ak[0, i] = cc * (mm[i] + Pp[i] * mm[i+1])
        if i < K_REP - 1: Ak[i+1, i] = Pp[i]
    return eig_analysis(Ak)[0]
p0, p1 = params(Y0), params(Y1)
d = p1 - p0
# groups: fertility by class (11), mortality by 5-yr group 0-4..50-54 (11), mortality 55+ (1), ffab (1)
groups = [("f", i, [i]) for i in range(K_REP)]
groups += [("m", g_, list(range(K_REP + 5*g_, K_REP + 5*g_ + 5))) for g_ in range(11)]
groups += [("m55", 0, list(range(K_REP + 55, K_REP + 101)))]
groups += [("srb", 0, [len(p0) - 1])]
N = 50
contrib = np.zeros(len(groups))
for s in (np.arange(N) + 0.5) / N:
    base = p0 + s * d
    for j, (_, _, idx) in enumerate(groups):
        h = 0.5 / N
        up = base.copy(); dn = base.copy()
        up[idx] += h * d[idx]; dn[idx] -= h * d[idx]
        contrib[j] += lam_params(up) - lam_params(dn)
lam0, lam1 = lam_params(p0), lam_params(p1)
res["horiuchi"] = dict(lam0=lam0, lam1=lam1, dlam=lam1-lam0, total=contrib.sum(),
                       fert=contrib[:K_REP].tolist(), mort=contrib[K_REP:K_REP+11].tolist(),
                       mort55=contrib[K_REP+11], srb=contrib[-1],
                       fert_sum=contrib[:K_REP].sum(), mort_sum=contrib[K_REP:K_REP+12].sum())
# ASFRs by group for 2003 and 2023 (per 1000)
res["asfr2003"] = (p0[:K_REP]*1000).tolist(); res["asfr2023"] = (p1[:K_REP]*1000).tolist()
json.dump(res, open(f"{OUT}/extra.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
