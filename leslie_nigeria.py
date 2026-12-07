"""
Eigenvalue-based analysis of an age-structured (Leslie) model for the female
population of Nigeria, using UN World Population Prospects 2024 inputs
(wpp2024 R data package, medium variant).

Usage:  python3 -I leslie_nigeria.py <dir with ng_*.csv> <output dir>
"""
import sys, json
import numpy as np
import pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
mx_all = pd.read_csv(f"{DATA}/ng_mx.csv")
pa_all = pd.read_csv(f"{DATA}/ng_pasfr.csv")
tf_est = pd.read_csv(f"{DATA}/ng_tfr.csv")
tf_prj = pd.read_csv(f"{DATA}/ng_tfrproj.csv")
sr_all = pd.read_csv(f"{DATA}/ng_srb.csv")
po_all = pd.read_csv(f"{DATA}/ng_popF.csv")
e0_all = pd.read_csv(f"{DATA}/ng_e0.csv")
mi_all = pd.read_csv(f"{DATA}/ng_misc.csv")

W = 5                      # width of age classes and projection interval (years)
K_REP = 11                 # classes 0-4,...,50-54 (last class with positive fertility)
OPEN = 85                  # open age group for the full (extended) matrix

def tfr(year):
    s = tf_est[tf_est.year == year]
    if len(s): return float(s.tfr.iloc[0])
    return float(tf_prj[tf_prj.year == year].tfr.iloc[0])

def single_year_inputs(year, mx_scale=None, fert_scale=1.0):
    """Return single-year female mx (0..100) and ASFR f_x (0..100)."""
    m = mx_all[mx_all.year == year].sort_values("age").mxF.to_numpy().copy()
    if mx_scale is not None:
        m = m * mx_scale
    p = np.zeros(101)
    pa = pa_all[pa_all.year == year]
    p[pa.age.to_numpy()] = pa.pasfr.to_numpy()
    f = tfr(year) * p / 100.0 * fert_scale
    return m, f

def life_table(m):
    """Single-year female life table with radix l0 = 1 (ages 0..100+)."""
    m0 = m[0]
    # Andreev & Kingkade (2015) a0 for females
    if m0 < 0.01724:   a0 = 0.14903 - 2.05527 * m0
    elif m0 < 0.06891: a0 = 0.04667 + 3.88089 * m0
    else:              a0 = 0.31411
    a = np.full(101, 0.5); a[0] = a0
    q = m / (1 + (1 - a) * m); q[-1] = 1.0
    l = np.ones(101)
    for x in range(1, 101): l[x] = l[x - 1] * (1 - q[x - 1])
    d = l * q
    L = np.empty(101)
    L[:-1] = l[1:] + a[:-1] * d[:-1]
    L[-1] = l[-1] / m[-1]
    return l, L

def grouped(L, f, popw):
    """5-year nLx (0-4..80-84, 85+), and 5-year ASFRs weighted by popw."""
    nL = np.array([L[x:x + 5].sum() for x in range(0, OPEN, 5)] + [L[OPEN:].sum()])
    T90 = L[90:].sum()
    nm = np.array([(f[x:x + 5] * popw[x:x + 5]).sum() / popw[x:x + 5].sum()
                   for x in range(0, OPEN, 5)] + [0.0])
    return nL, nm, T90

def pop_weights(year):
    y = min(year, 2023)          # single-year population estimates end in 2023
    return po_all[po_all.year == y].sort_values("age").popF.to_numpy()

def leslie(year, mx_scale=None, fert_scale=1.0, extended=False, return_parts=False):
    m, f = single_year_inputs(year, mx_scale, fert_scale)
    l, L = life_table(m)
    nL, nm, T90 = grouped(L, f, pop_weights(year))
    srb = float(sr_all[sr_all.year == year].srb.iloc[0])
    ffab = 1.0 / (1.0 + srb)
    n = len(nL)                                   # 18 classes: 0-4 ... 80-84, 85+
    P = np.empty(n)
    P[:-2] = nL[1:-1] / nL[:-2]                   # closed groups
    # survival from 80-84 into 85+ :  T85 / T80 ; survival within 85+ : T90 / T85
    T80 = nL[-2] + nL[-1]; T85 = nL[-1]
    P[-2] = T85 / T80
    P[-1] = T90 / T85
    c = ffab * nL[0] / 2.0                        # births surviving to class 0-4 (per l0 = 1)
    Fe = np.zeros(n)
    for i in range(n - 1):
        Fe[i] = c * (nm[i] + P[i] * nm[i + 1])
    k = n if extended else K_REP
    A = np.zeros((k, k))
    A[0, :] = Fe[:k]
    for i in range(k - 1):
        A[i + 1, i] = P[i]
    if extended:
        A[-1, -1] = P[-1]
    if return_parts:
        return A, dict(nL=nL, nm=nm, P=P, F=Fe, ffab=ffab, srb=srb, L=L, l=l, f=f, m=m)
    return A

def eig_analysis(A):
    vals, R = np.linalg.eig(A)
    order = np.argsort(-np.abs(vals)); vals = vals[order]; R = R[:, order]
    lam = vals[0].real
    w = np.abs(R[:, 0].real); w = w / w.sum()
    valsL, Lv = np.linalg.eig(A.T)
    j = np.argmax(valsL.real)
    v = np.abs(Lv[:, j].real); v = v / v[0]
    S = np.outer(v, w) / (v @ w)
    E = A * S / lam
    return lam, vals, w, v, S, E

def lam_of(**kw):
    return eig_analysis(leslie(**kw))[0]

res = {}
YEAR = 2023
A, parts = leslie(YEAR, return_parts=True)
lam, vals, w, v, S, E = eig_analysis(A)
r = np.log(lam) / W
lam2 = vals[1]; rho = lam / abs(lam2)
res["baseline"] = dict(
    year=YEAR, tfr=tfr(YEAR), srb=parts["srb"], ffab=parts["ffab"],
    e0F_wpp=float(e0_all[e0_all.year == YEAR].e0F.iloc[0]),
    e0F_lt=float(parts["L"].sum()), lam=lam, r=r, lam2=[lam2.real, lam2.imag],
    abs_lam2=abs(lam2), rho=rho, t10_steps=np.log(10) / np.log(rho),
    period_steps=2 * np.pi / abs(np.angle(lam2)),
    eigs=[[z.real, z.imag, abs(z)] for z in vals])

# --- life-table and fertility inputs table
nL, nm, P, F = parts["nL"], parts["nm"], parts["P"], parts["F"]
ages = [f"{x}--{x+4}" for x in range(0, OPEN, 5)] + ["85+"]
tab = pd.DataFrame(dict(age=ages, nL=nL, asfr=nm * 1000, P=P, F=F))
tab.to_csv(f"{OUT}/inputs_{YEAR}.csv", index=False)

# --- NRR, mean generation time, single-year Lotka r (discretisation check)
f, L = parts["f"], parts["L"]
phi = parts["ffab"] * f * L                       # net maternity (single-year)
R0 = phi.sum()
ages_mid = np.arange(101) + 0.5
from scipy.optimize import brentq
r_lotka = brentq(lambda rr: (np.exp(-rr * ages_mid) * phi).sum() - 1, -0.1, 0.2)
T_gen = np.log(R0) / r_lotka
mu1 = (ages_mid * phi).sum() / R0
res["baseline"].update(R0=R0, r_lotka=r_lotka, T_gen=T_gen, mu1=mu1,
                        lam1yr_from5=lam ** (1 / 5), lam1yr_lotka=np.exp(r_lotka),
                        replacement_tfr=tfr(YEAR) / R0,
                        cnmr_wpp=float(mi_all[mi_all.year == YEAR].NatChangeRT.iloc[0]),
                        growth_wpp=float(mi_all[mi_all.year == YEAR].growthrate.iloc[0]))
# single-year Leslie matrix (ages 0..54) for robustness
c1 = parts["ffab"] * L[0] / 2.0
k1 = 55
A1 = np.zeros((k1, k1))
for i in range(k1):
    Pi = L[i + 1] / L[i]
    A1[0, i] = c1 * (f[i] + Pi * f[i + 1])
    if i < k1 - 1: A1[i + 1, i] = Pi
lam_1 = eig_analysis(A1)[0]
res["baseline"]["lam_single_year_matrix"] = lam_1

# check with uploaded UN Data Portal value (ASFR 15-19, 2023 = 86.432 per 1000)
res["baseline"]["asfr1519_computed"] = nm[3] * 1000

# --- stable distribution (extended matrix) vs observed 2023
Aext = leslie(YEAR, extended=True)
lam_e, vals_e, w_e, v_e, _, _ = eig_analysis(Aext)
popw = pop_weights(YEAR)
obs = np.array([popw[x:x + 5].sum() for x in range(0, OPEN, 5)] + [popw[OPEN:].sum()])
obs_p = obs / obs.sum()
res["stable"] = dict(lam_ext=lam_e, w_ext=w_e.tolist(), obs=obs_p.tolist(),
                     keyfitz_delta=0.5 * np.abs(obs_p - w_e).sum(),
                     w_core=w.tolist(), v_core=v.tolist(),
                     share_under15_stable=w_e[:3].sum(), share_under15_obs=obs_p[:3].sum(),
                     mean_age_stable=float((np.array([2.5 + 5 * i for i in range(17)] + [90]) * w_e).sum()),
                     mean_age_obs=float((np.array([2.5 + 5 * i for i in range(17)] + [90]) * obs_p).sum()))

# --- sensitivities / elasticities (matrix elements)
res["sens"] = dict(S_first_row=S[0].tolist(), S_sub=[S[i + 1, i] for i in range(K_REP - 1)],
                   E_first_row=E[0].tolist(), E_sub=[E[i + 1, i] for i in range(K_REP - 1)],
                   E_fert_total=E[0].sum(), E_surv_total=sum(E[i + 1, i] for i in range(K_REP - 1)),
                   inv_gen_matrix=1 / ((np.arange(1, K_REP + 1) * E[0]).sum()))

# --- lower-level elasticities: ASFR of each age group and mortality of each age group
def lam_perturb(fert_group=None, mort_group=None, h=1e-4, year=YEAR):
    m, f0 = single_year_inputs(year)
    fs = np.ones(101); ms = np.ones(101)
    if fert_group is not None: fs[fert_group * 5:fert_group * 5 + 5] *= (1 + h)
    if mort_group is not None:
        lo = mort_group * 5; hi = 101 if mort_group == 17 else lo + 5
        ms[lo:hi] *= (1 + h)
    # rebuild with perturbed vectors
    l, L = life_table(m * ms)
    nL, nmv, T90 = grouped(L, f0 * fs, pop_weights(year))
    srb = float(sr_all[sr_all.year == year].srb.iloc[0]); ffab = 1 / (1 + srb)
    Pp = nL[1:-1] / nL[:-2]
    c = ffab * nL[0] / 2
    Ak = np.zeros((K_REP, K_REP))
    for i in range(K_REP):
        Ak[0, i] = c * (nmv[i] + Pp[i] * nmv[i + 1])
        if i < K_REP - 1: Ak[i + 1, i] = Pp[i]
    return eig_analysis(Ak)[0]

h = 1e-4
el_f = [(lam_perturb(fert_group=g, h=h) - lam) / (lam * h) for g in range(K_REP)]
el_m = [(lam_perturb(mort_group=g, h=h) - lam) / (lam * h) for g in range(K_REP)]
res["lower"] = dict(el_fert=el_f, el_mort=el_m, sum_fert=sum(el_f), sum_mort=sum(el_m))

# --- scenarios: scaling fertility and mortality
phis = np.round(np.arange(0.40, 1.2001, 0.05), 2)
psis = np.round(np.arange(0.0, 2.0001, 0.1), 2)
sc_f = [(p, lam_of(year=YEAR, fert_scale=p)) for p in phis]
sc_m = [(q, lam_of(year=YEAR, mx_scale=np.full(101, q) if q > 0 else np.full(101, 1e-9))) for q in psis]
phi_star = brentq(lambda p: lam_of(year=YEAR, fert_scale=p) - 1, 0.2, 1.0)
# linear (elasticity) prediction for a 10% change
lam_f10 = lam_of(year=YEAR, fert_scale=0.9)
lam_m10 = lam_of(year=YEAR, mx_scale=np.full(101, 0.9))
lam_f10p = lam_of(year=YEAR, fert_scale=1.1)
lam_m10p = lam_of(year=YEAR, mx_scale=np.full(101, 1.1))
res["scen"] = dict(fert=sc_f, mort=sc_m, phi_star=phi_star, tfr_star=phi_star * tfr(YEAR),
                   lam_f_minus10=lam_f10, lam_m_minus10=lam_m10,
                   lam_f_plus10=lam_f10p, lam_m_plus10=lam_m10p,
                   lin_f_minus10=lam * (1 - 0.1 * sum(el_f)),
                   lin_m_minus10=lam * (1 - 0.1 * sum(el_m)),
                   lam_zero_mort=lam_of(year=YEAR, mx_scale=np.full(101, 1e-9)))
# 2-D grid for a contour-like table
grid = {}
for p in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    for q in [0.5, 0.75, 1.0, 1.25]:
        grid[f"{p}_{q}"] = lam_of(year=YEAR, fert_scale=p, mx_scale=np.full(101, q))
res["scen"]["grid"] = grid

# --- trajectory of lambda over time (WPP estimates 1990-2023, medium variant 2024-2100)
traj = []
for y in list(range(1990, 2101, 5)) + [2023]:
    Ay, py = leslie(y, return_parts=True)
    ly = eig_analysis(Ay)[0]
    fy, Ly = py["f"], py["L"]
    R0y = (py["ffab"] * fy * Ly).sum()
    traj.append(dict(year=y, tfr=tfr(y), e0F=float(e0_all[e0_all.year == y].e0F.iloc[0]) if y <= 2023 else float(Ly.sum()),
                     lam=ly, r=np.log(ly) / W, R0=R0y))
traj = sorted(traj, key=lambda d: d["year"])
res["traj"] = traj
yrs = list(range(2023, 2101))
R0s = []
for y in yrs:
    Ay, py = leslie(y, return_parts=True)
    R0s.append((py["ffab"] * py["f"] * py["L"]).sum())
cross = next((y for y, R in zip(yrs, R0s) if R < 1), None)
res["traj_cross_year"] = cross

# --- LTRE 2003 vs 2023
Y0, Y1 = 2003, 2023
def lam_mix(fy, my):
    """lambda with fertility (ASFR, SRB) from year fy and mortality from year my."""
    m, _ = single_year_inputs(my)
    _, f = single_year_inputs(fy)
    l, L = life_table(m)
    nL, nmv, T90 = grouped(L, f, pop_weights(fy))
    srb = float(sr_all[sr_all.year == fy].srb.iloc[0]); ffab = 1 / (1 + srb)
    Pp = nL[1:-1] / nL[:-2]; c = ffab * nL[0] / 2
    Ak = np.zeros((K_REP, K_REP))
    for i in range(K_REP):
        Ak[0, i] = c * (nmv[i] + Pp[i] * nmv[i + 1])
        if i < K_REP - 1: Ak[i + 1, i] = Pp[i]
    return eig_analysis(Ak)[0], Ak
l00, A0 = lam_mix(Y0, Y0); l11, A1m = lam_mix(Y1, Y1)
l10, _ = lam_mix(Y1, Y0); l01, _ = lam_mix(Y0, Y1)
C_f = 0.5 * ((l10 - l00) + (l11 - l01))
C_m = 0.5 * ((l01 - l00) + (l11 - l10))
Amid = 0.5 * (A0 + A1m)
_, _, _, _, Smid, _ = eig_analysis(Amid)
D = A1m - A0
C_el = D * Smid
res["ltre"] = dict(y0=Y0, y1=Y1, lam0=l00, lam1=l11, dlam=l11 - l00, C_fert=C_f, C_mort=C_m,
                   tfr0=tfr(Y0), tfr1=tfr(Y1),
                   e0F0=float(e0_all[e0_all.year == Y0].e0F.iloc[0]),
                   e0F1=float(e0_all[e0_all.year == Y1].e0F.iloc[0]),
                   first_order_total=C_el.sum(),
                   first_order_row1=C_el[0].tolist(),
                   first_order_sub=[C_el[i + 1, i] for i in range(K_REP - 1)],
                   first_order_row1_sum=C_el[0].sum(),
                   first_order_sub_sum=sum(C_el[i + 1, i] for i in range(K_REP - 1)),
                   interaction=(l11 - l10) - (l01 - l00))

# --- projection from observed 2023 structure with constant 2023 rates, and momentum
x = obs.copy()                       # thousands of females, mid-2023
proj = [dict(t=0, year=2023, N=x.sum(), delta=0.5 * np.abs(x / x.sum() - w_e).sum(), ratio=None)]
for t in range(1, 21):
    xn = Aext @ x
    proj.append(dict(t=t, year=2023 + 5 * t, N=xn.sum(),
                     delta=0.5 * np.abs(xn / xn.sum() - w_e).sum(), ratio=xn.sum() / x.sum()))
    x = xn
res["proj"] = proj
# momentum: fertility instantly scaled to replacement (lambda = 1)
Astar = leslie(YEAR, fert_scale=phi_star, extended=True)
ls, _, ws, vs, _, _ = eig_analysis(Astar)
ws = ws / ws.sum()
Nult = (vs @ obs) / (vs @ ws)
xm = obs.copy(); traj_m = [xm.sum()]
for t in range(60):
    xm = Astar @ xm; traj_m.append(xm.sum())
res["momentum"] = dict(lam_star=ls, M=Nult / obs.sum(), M_proj=traj_m[-1] / obs.sum(),
                       N0=obs.sum(), Nult=Nult, path=traj_m[:21])

# --- matrix for display (core, 2023)
res["A_core"] = A.tolist()
with open(f"{OUT}/results.json", "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps({k: res[k] for k in ["baseline", "lower", "momentum", "ltre"]}, indent=1, default=float))
print("phi*", phi_star, "TFR*", phi_star * tfr(YEAR), "cross", cross)
