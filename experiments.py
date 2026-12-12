# -*- coding: utf-8 -*-
"""Верифікація та факторний експеримент для моделі приймального відділення."""
import itertools, json, math, statistics as st
from scipy import stats
from clinic_sim import Params, ClinicModel, replicate

OUT = {}

# ---------- 1. Базовий режим і визначення кількості прогонів ----------
pilot = replicate(Params(), 30, seed0=1)
y = [r["sojourn"] for r in pilot]
s_p = st.stdev(y); eps = 1.0; t95 = stats.t.ppf(0.975, 29)
n_req = math.ceil((t95 * s_p / eps) ** 2)
OUT["pilot"] = {"mean": st.mean(y), "sd": s_p, "t": t95, "eps": eps, "n_req": n_req}

N_DAYS = n_req   # кількість прогонів (робочих днів), визначена за пілотною серією
base = replicate(Params(), N_DAYS, seed0=1001)
keys = ["n", "n_1", "n_2", "n_3", "sojourn", "sojourn_1", "sojourn_2", "sojourn_3", "wait_doc",
        "util_REG", "util_NURSE", "util_DOC", "lq_REG", "lq_NURSE", "lq_DOC",
        "maxq_REG", "maxq_NURSE", "maxq_DOC", "overtime", "t_end"]
def summary(rs):
    d = {}
    for k in keys:
        v = [r[k] for r in rs]
        m = st.mean(v); s = st.stdev(v)
        d[k] = {"mean": m, "sd": s, "hw": stats.t.ppf(0.975, len(v) - 1) * s / math.sqrt(len(v))}
    return d
OUT["base"] = summary(base)
OUT["base_days_sojourn"] = [r["sojourn"] for r in base]

# ---------- 2. Трасування подій (перші події одного дня) ----------
m = ClinicModel(Params(), seed=5, trace=True); m.run()
OUT["trace"] = m.log[:24]

# ---------- 3. Верифікація: порівняння з аналітикою M/M/1 ----------
ver = []
for lam, mu in ((3.0, 5.0), (4.0, 5.0), (4.5, 5.0)):
    rho = lam / mu
    W = 1 / (mu - lam) * 60; Wq = rho / (mu - lam) * 60; Lq = rho ** 2 / (1 - rho)
    sims = [ClinicModel(Params(mm1_mode=True, mm1_lambda=lam, mm1_mu=mu, horizon=60000.0), seed=50 + i).run()
            for i in range(10)]
    def ci(k):
        v = [s[k] for s in sims]; return st.mean(v), stats.t.ppf(0.975, 9) * st.stdev(v) / math.sqrt(10)
    ver.append({"lam": lam, "mu": mu, "rho": rho, "W": W, "Wq": Wq, "Lq": Lq,
                "W_sim": ci("sojourn"), "Wq_sim": ci("wait_doc"), "Lq_sim": ci("lq_DOC"),
                "rho_sim": ci("util_DOC")})
OUT["verif_mm1"] = ver

# ---------- 4. Верифікація: реакція виходів на зміну входів ----------
sens = []
for lam2 in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0):
    rs = replicate(Params(lam_walkin=lam2), N_DAYS, seed0=2001)
    sens.append({"lam2": lam2, "n": st.mean(r["n"] for r in rs), "sojourn": st.mean(r["sojourn"] for r in rs),
                 "wait_doc": st.mean(r["wait_doc"] for r in rs), "util_DOC": st.mean(r["util_DOC"] for r in rs),
                 "overtime": st.mean(r["overtime"] for r in rs)})
OUT["sens_lam2"] = sens
sens_m = []
for dm in (8, 10, 12, 14, 16):
    rs = replicate(Params(doc_mean_app=dm), N_DAYS, seed0=2001)
    sens_m.append({"dm": dm, "sojourn": st.mean(r["sojourn"] for r in rs), "wait_doc": st.mean(r["wait_doc"] for r in rs),
                   "util_DOC": st.mean(r["util_DOC"] for r in rs), "overtime": st.mean(r["overtime"] for r in rs)})
OUT["sens_dm"] = sens_m

# ---------- 5. Повний факторний експеримент 2^3 ----------
LV = {"x1": (0.5, 1.0), "x2": (10.0, 14.0), "x3": (1.5, 2.0)}   # λ2, пац/год; t_л, хв; λ1, пац/год
M_PAR, K = 3, N_DAYS
def run_point(x1v, x2v, x3v, seed):
    rs = replicate(Params(lam_walkin=x1v, doc_mean_app=x2v, slot=60.0 / x3v), K, seed0=seed)
    return st.mean(r["sojourn"] for r in rs), st.mean(r["util_DOC"] for r in rs), st.mean(r["overtime"] for r in rs)
rows = []
plan = list(itertools.product((-1, 1), repeat=3))
plan = [(c, b, a) for a, b, c in plan]  # x1 змінюється найчастіше
for i, (a, b, c) in enumerate(plan):
    nat = (LV["x1"][(a + 1) // 2], LV["x2"][(b + 1) // 2], LV["x3"][(c + 1) // 2])
    ys, us, ot = [], [], []
    for j in range(M_PAR):
        yv, uv, ov = run_point(*nat, seed=100000 + 10000 * i + 1000 * j)
        ys.append(yv); us.append(uv); ot.append(ov)
    rows.append({"x": (a, b, c), "nat": nat, "y": ys, "ym": st.mean(ys), "s2": st.variance(ys),
                 "util": st.mean(us), "ot": st.mean(ot)})
N = len(rows)
f1 = M_PAR - 1
s2 = [r["s2"] for r in rows]
G = max(s2) / sum(s2)
Fq = stats.f.ppf(1 - 0.05 / N, f1, (N - 1) * f1)
Gcr = Fq / (Fq + N - 1)
s2y = sum(s2) / N
s2b = s2y / (N * M_PAR)
names = ["b0", "b1", "b2", "b3", "b12", "b13", "b23", "b123"]
def cols(x):
    a, b, c = x; return [1, a, b, c, a * b, a * c, b * c, a * b * c]
B = [sum(cols(r["x"])[k] * r["ym"] for r in rows) / N for k in range(8)]
tv = [abs(b) / math.sqrt(s2b) for b in B]
f2 = N * f1
tcr = stats.t.ppf(0.975, f2)
sig = [bool(t > tcr) for t in tv]
d = int(sum(sig))
yhat = [sum(B[k] * cols(r["x"])[k] for k in range(8) if sig[k]) for r in rows]
if d < N:
    s2ad = M_PAR / (N - d) * sum((r["ym"] - yh) ** 2 for r, yh in zip(rows, yhat))
    F = s2ad / s2y; Fcr = stats.f.ppf(0.95, N - d, f2)
else:
    s2ad = F = Fcr = None
# центральна точка
c_nat = tuple(sum(v) / 2 for v in LV.values())
y0 = [run_point(*c_nat, seed=900000 + 1000 * j)[0] for j in range(M_PAR)]
y0m = st.mean(y0)
t0 = abs(y0m - B[0]) / math.sqrt(s2y * (1 / M_PAR + 1 / (N * M_PAR)))
OUT["fe"] = {"LV": LV, "m": M_PAR, "K": K, "rows": rows, "G": G, "Gcr": Gcr, "s2y": s2y, "s2b": s2b,
             "B": dict(zip(names, B)), "t": dict(zip(names, tv)), "tcr": tcr, "sig": dict(zip(names, sig)), "d": d,
             "yhat": yhat, "s2ad": s2ad, "F": F, "Fcr": Fcr, "center": {"nat": c_nat, "y": y0, "ym": y0m, "t": t0}}

# ---------- 6. Альтернативні варіанти організації роботи ----------
scen = {
    "Базовий варіант": Params(),
    "Високий потік без запису (λ2 = 1,5 пац/год)": Params(lam_walkin=1.5),
    "λ2 = 1,5; друга медсестра": Params(lam_walkin=1.5, n_nurses=2),
    "λ2 = 1,5; інтервал запису 45 хв": Params(lam_walkin=1.5, slot=45.0),
    "λ2 = 1,5; прийом записаних скорочено до 10 хв": Params(lam_walkin=1.5, doc_mean_app=10.0),
    "λ2 = 1,5; 2/3 рецептів і довідок онлайн (λ3 = 0,5)": Params(lam_walkin=1.5, lam_prescr=0.5),
    "λ2 = 1,5; другий лікар": Params(lam_walkin=1.5, n_doctors=2),
}
OUT["scen"] = {}
for k, p in scen.items():
    rs = replicate(p, N_DAYS, seed0=3001)
    OUT["scen"][k] = {q: st.mean(r[q] for r in rs) for q in ("n", "sojourn", "sojourn_2", "wait_doc", "util_DOC", "util_NURSE", "overtime")}

json.dump(OUT, open("results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
fe = OUT["fe"]
print("pilot", OUT["pilot"])
print("G", G, Gcr, "tcr", tcr)
for n_, b, t, s in zip(names, B, tv, sig): print(n_, round(b, 3), round(t, 2), s)
print("d", d, "F", F, Fcr, "center", y0m, t0)
for r, yh in zip(rows, yhat): print(r["x"], r["nat"], [round(v, 2) for v in r["y"]], round(r["ym"], 2), round(r["s2"], 3), round(yh, 2))
for v in ver: print(v)
for k, v in OUT["scen"].items(): print(k, {a: round(b, 2) for a, b in v.items()})
