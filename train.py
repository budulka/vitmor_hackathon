#!/usr/bin/env python3
"""Навчання моделі IRES. Записує model.joblib, який читає predict.py.

    python train.py --train WinOmicsHack_YP_IRES_train.tsv --out model.joblib
"""
import argparse, json, os, time
import numpy as np, pandas as pd, joblib
from multiprocessing import Pool
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import KFold
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

import ires_pipeline as ip

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="WinOmicsHack_YP_IRES_train.tsv")
ap.add_argument("--out", default="model.joblib")
ap.add_argument("--no-struct", action="store_true", help="пропустити ViennaRNA")
ap.add_argument("--no-rfam", action="store_true", help="пропустити Infernal/Rfam")
A = ap.parse_args()

np.random.seed(ip.SEED)
N_CPU = len(os.sched_getaffinity(0))
try:
    import torch; DEV = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEV = "cpu"
print(f"ядер {N_CPU} | XGBoost {DEV} | сід {ip.SEED}")

df = pd.read_csv(A.train, sep="\t")
df["sequence"] = df["sequence"].str.upper().str.replace("U", "T", regex=False)
seqs = df["sequence"].tolist()
Y = df[ip.LOGC].to_numpy(float)
MSK = ~np.isnan(Y)
print("навчальних:", df.shape)

USE_STRUCT = (not A.no_struct) and ip.have_vienna()
USE_RFAM = (not A.no_rfam) and ip.have_infernal()
print("структура:", USE_STRUCT, "| Rfam:", USE_RFAM)

# --- k-мери ---
VEC = CountVectorizer(analyzer="char", ngram_range=(ip.K, ip.K), lowercase=False,
                      dtype=np.float32)
VEC.fit(seqs)

def kmer_block(ss):
    n = np.array([len(s) for s in ss], np.float32)[:, None]
    C = VEC.transform(ss).multiply(1.0 / (n - ip.K + 1))
    gc = np.array([(s.count("G") + s.count("C")) / max(len(s), 1) for s in ss], np.float32)
    ex = np.column_stack([n[:, 0] / 1000.0, gc]).astype(np.float32)
    return sparse.hstack([sparse.csr_matrix(C), sparse.csr_matrix(ex)]).tocsr()

# --- мотиви ---
MOT = np.array([ip.motif_feats(s) for s in seqs], np.float32)
SC_MOT = StandardScaler().fit(np.nan_to_num(MOT))

# --- структура ---
SC_ST, FAM_COLS, SC_BS = None, None, None
if USE_STRUCT:
    t0 = time.time()
    with Pool(N_CPU) as p:
        ST = np.array(p.map(ip.struct_feats, seqs, chunksize=8), np.float32)
    print("структура за %.0f с" % (time.time() - t0))
    SC_ST = StandardScaler().fit(np.nan_to_num(ST))
else:
    ST = None

if USE_RFAM:
    t0 = time.time()
    cm = ip.build_cm_db()
    BS = ip.cmscan_scores(seqs, df["guid"], tag="train", cm_file=cm, n_cpu=N_CPU)
    FAM_COLS = list(BS.columns)
    SC_BS = StandardScaler().fit(BS.to_numpy(np.float32))
    print("Rfam за %.0f с | родин %d" % (time.time() - t0, len(FAM_COLS)))
else:
    BS = None

def assemble(ss, guids, tag):
    blocks = [kmer_block(ss),
              sparse.csr_matrix(SC_MOT.transform(
                  np.nan_to_num(np.array([ip.motif_feats(s) for s in ss], np.float32))))]
    if USE_STRUCT:
        with Pool(N_CPU) as p:
            S = np.array(p.map(ip.struct_feats, ss, chunksize=8), np.float32)
        blocks.insert(1, sparse.csr_matrix(SC_ST.transform(np.nan_to_num(S))))
    if USE_RFAM:
        B = ip.cmscan_scores(ss, guids, fam_cols=FAM_COLS, tag=tag, n_cpu=N_CPU)
        blocks.insert(1, sparse.csr_matrix(SC_BS.transform(B.to_numpy(np.float32))))
    return sparse.hstack(blocks).tocsr()

# збираємо навчальну матрицю з уже порахованих частин
blocks = [kmer_block(seqs)]
if USE_RFAM:
    blocks.append(sparse.csr_matrix(SC_BS.transform(BS.to_numpy(np.float32))))
if USE_STRUCT:
    blocks.append(sparse.csr_matrix(SC_ST.transform(np.nan_to_num(ST))))
blocks.append(sparse.csr_matrix(SC_MOT.transform(np.nan_to_num(MOT))))
XM = sparse.hstack(blocks).tocsr()
print("матриця ознак:", XM.shape)

XGB = dict(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8,
           colsample_bytree=0.5, min_child_weight=2, tree_method="hist",
           device=DEV, eval_metric="logloss", n_jobs=N_CPU, random_state=ip.SEED, verbosity=0)
XGBR = dict(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
            colsample_bytree=0.5, min_child_weight=3, reg_lambda=1.0, tree_method="hist",
            device=DEV, n_jobs=N_CPU, random_state=ip.SEED, verbosity=0)

# --- чесна оцінка (KFold без груп: бенчмарк ділили випадково) ---
Po = np.full((len(df), 3), np.nan); Pc = np.full_like(Po, np.nan); Ma = np.full_like(Po, np.nan)
for tr, te in KFold(5, shuffle=True, random_state=ip.SEED).split(XM):
    for j in range(3):
        trj = tr[MSK[tr, j]]; y = Y[trj, j]; act = y > 0
        spw = (~act).sum() / max(act.sum(), 1)
        Pc[te, j] = XGBClassifier(scale_pos_weight=spw, **XGB).fit(
            XM[trj], act.astype(int)).predict_proba(XM[te])[:, 1]
        Ma[te, j] = XGBRegressor(**XGBR).fit(XM[trj[act]], Y[trj[act], j]).predict(XM[te])
        reg = XGBRegressor(**XGBR).fit(XM[trj], y)
        a, b = np.polyfit(reg.predict(XM[trj])[act], y[act], 1)
        Po[te, j] = a * reg.predict(XM[te]) + b

def score(P):
    tot, det = 0.0, {}
    for j, (nm, lc, R_hi, kap) in enumerate(ip.CELLS):
        m = MSK[:, j]; yt = Y[m, j]; yp = P[m, j]; act = yt > 0; pi = act.mean()
        ap_ = average_precision_score(act, yp)
        b1 = 7 * np.clip((ap_ - pi) / (1 - pi), 0, 1)
        b2 = 6 * np.clip(spearmanr(yt[act], yp[act]).statistic, 0, 1)
        rmse = float(np.sqrt(np.mean((yt[act] - yp[act]) ** 2)))
        b3 = 5 * np.clip((R_hi - rmse) / (R_hi - ip.R_LO), 0, 1)
        det[nm] = dict(AUPRC=round(ap_, 3), RMSE=round(rmse, 3),
                       b1=round(b1, 2), b2=round(b2, 2), b3=round(b3, 2))
        tot += b1 + b2 + b3
    rhos = []
    for a_, b_ in [(0, 1), (0, 2), (1, 2)]:
        m = MSK[:, a_] & MSK[:, b_]
        rhos.append(spearmanr(Y[m, a_] - Y[m, b_], P[m, a_] - P[m, b_]).statistic)
    b4 = 21 * np.clip(float(np.mean(rhos)), 0, 1)
    return tot + b4, det, b4

GAM, CAP = [0.25, 0.5, 1, 2, 3, 5, 8], [0.0, 0.25, 0.5, 0.75, 1.0]
G, C = [1.0] * 3, [1.0] * 3
mk = lambda G, C: Po + ((np.clip(Pc, 0, 1) ** np.asarray(G, float)[None, :])
                        * np.asarray(C, float)[None, :]) * (Ma - Po)
for _ in range(3):
    for j in range(3):
        G[j], C[j] = max(((score(mk(G[:j] + [g] + G[j + 1:], C[:j] + [c] + C[j + 1:]))[0], g, c)
                          for g in GAM for c in CAP), key=lambda t: t[0])[1:]
TOT, DET, B4 = score(mk(G, C))
print(json.dumps(DET, ensure_ascii=False, indent=2))
print("блок 4: %.1f | РАЗОМ %.1f / 75" % (B4, TOT))
print("γ:", G, "| вага:", C)

# --- фінальне навчання на всіх даних ---
FINAL = {}
for j, (nm, lc, R_hi, kap) in enumerate(ip.CELLS):
    m = MSK[:, j]; Xm = XM[m]; y = Y[m, j]; act = y > 0
    spw = (~act).sum() / max(act.sum(), 1)
    reg = XGBRegressor(**XGBR).fit(Xm, y)
    a, b = np.polyfit(reg.predict(Xm)[act], y[act], 1)
    FINAL[nm] = dict(clf=XGBClassifier(scale_pos_weight=spw, **XGB).fit(Xm, act.astype(int)),
                     mag=XGBRegressor(**XGBR).fit(Xm[act], y[act]), reg=reg,
                     a=float(a), b=float(b), gamma=float(G[j]), cap=float(C[j]))

joblib.dump(dict(VEC=VEC, SC_MOT=SC_MOT, SC_ST=SC_ST, SC_BS=SC_BS, FAM_COLS=FAM_COLS,
                 USE_STRUCT=USE_STRUCT, USE_RFAM=USE_RFAM, FINAL=FINAL,
                 K=ip.K, SEED=ip.SEED, cv_score=float(TOT), n_features=int(XM.shape[1])),
            A.out)
print("збережено ->", A.out)
