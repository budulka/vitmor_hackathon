#!/usr/bin/env python3
"""Інференс IRES: приймає CSV у форматі сабміту БЕЗ прогнозів, пише формат сабміту.

    python predict.py --in submission_template.csv --out submission_Team.csv
    python predict.py --in benchmark.csv --out submission_Team.csv --model model.joblib

Вхід: CSV з колонками guid, sequence (колонки rel_* можуть бути порожні або відсутні).
Вихід: guid, sequence, rel_mtubes, rel_tcell, rel_hepa — скінченні, строго додатні.
"""
import argparse, os, sys
import numpy as np, pandas as pd, joblib
from multiprocessing import Pool
from scipy import sparse

import ires_pipeline as ip

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", dest="out", default="submission.csv")
ap.add_argument("--model", default="model.joblib")
A = ap.parse_args()

np.random.seed(ip.SEED)
N_CPU = len(os.sched_getaffinity(0))
M = joblib.load(A.model)
print("модель:", A.model, "| ознак", M["n_features"],
      "| структура", M["USE_STRUCT"], "| Rfam", M["USE_RFAM"])

bench = pd.read_csv(A.inp)
if "sequence" not in bench.columns:
    sys.exit("У вхідному CSV немає колонки 'sequence'.")
bench = bench[bench["sequence"].notna() & (bench["sequence"].astype(str).str.len() > 0)]
bench = bench.reset_index(drop=True)
if len(bench) == 0:
    sys.exit("У вхідному CSV немає жодної послідовності — це порожній шаблон. "
             "Потрібен файл із заповненою колонкою sequence.")
guids = bench["guid"] if "guid" in bench.columns else pd.Series(np.arange(len(bench)))
seqs = [str(s).upper().replace("U", "T") for s in bench["sequence"]]
print("послідовностей:", len(seqs))

VEC, K = M["VEC"], M["K"]
n = np.array([len(s) for s in seqs], np.float32)[:, None]
C = VEC.transform(seqs).multiply(1.0 / (n - K + 1))
gc = np.array([(s.count("G") + s.count("C")) / max(len(s), 1) for s in seqs], np.float32)
ex = np.column_stack([n[:, 0] / 1000.0, gc]).astype(np.float32)
blocks = [sparse.hstack([sparse.csr_matrix(C), sparse.csr_matrix(ex)]).tocsr()]

if M["USE_RFAM"]:
    cm = "ires.cm" if os.path.exists("ires.cm") else ip.build_cm_db()
    B = ip.cmscan_scores(seqs, guids, fam_cols=M["FAM_COLS"], tag="infer",
                         cm_file=cm, n_cpu=N_CPU)
    blocks.append(sparse.csr_matrix(M["SC_BS"].transform(B.to_numpy(np.float32))))

if M["USE_STRUCT"]:
    with Pool(N_CPU) as p:
        S = np.array(p.map(ip.struct_feats, seqs, chunksize=8), np.float32)
    blocks.append(sparse.csr_matrix(M["SC_ST"].transform(np.nan_to_num(S))))

MOT = np.array([ip.motif_feats(s) for s in seqs], np.float32)
blocks.append(sparse.csr_matrix(M["SC_MOT"].transform(np.nan_to_num(MOT))))

XQ = sparse.hstack(blocks).tocsr()
assert XQ.shape[1] == M["n_features"], (XQ.shape[1], M["n_features"])

out = pd.DataFrame({"guid": guids.to_numpy(), "sequence": bench["sequence"].to_numpy()})
for nm, lc, R_hi, kap in ip.CELLS:
    f = M["FINAL"][nm]
    old = f["a"] * f["reg"].predict(XQ) + f["b"]
    P = f["clf"].predict_proba(XQ)[:, 1]
    mag = f["mag"].predict(XQ)
    lg = old + ((np.clip(P, 0, 1) ** f["gamma"]) * f["cap"]) * (mag - old)
    rel = np.power(2.0, np.clip(lg, -30, 30))
    rel = np.nan_to_num(rel, nan=1.0, posinf=1e6, neginf=1e-6)
    out["rel_" + nm] = np.clip(rel, 1e-9, 1e9)

cols = ["rel_mtubes", "rel_tcell", "rel_hepa"]
V = out[cols].to_numpy()
assert np.isfinite(V).all() and (V > 0).all(), "є нескінченні або недодатні значення"
out.to_csv(A.out, index=False)
print("записано:", A.out, out.shape)
print(out.head().to_string())
