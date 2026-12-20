"""IRES activity prediction — спільний модуль ознак і моделі.

Ознаки: k-мери (завжди) + вторинна структура ViennaRNA + родини Rfam/Infernal
+ мотиви ITAF. Структура й Rfam НЕОБОВ'ЯЗКОВІ: якщо інструментів немає,
конвеєр працює на k-мерах і мотивах, лише з нижчою якістю. Склад ознак
фіксується під час навчання і точно відтворюється під час інференсу.
"""
import os, re, json, time, subprocess, urllib.request, gzip
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler

SEED = 42
K = 5
CELLS = [("mtubes", "log2_mtubes", 0.4911, 0.8518),
         ("tcell",  "log2_tcell",  0.6976, 1.0658),
         ("hepa",   "log2_hepa",   0.3858, 0.6422)]
LOGC = [c[1] for c in CELLS]
R_LO = 0.1247

# ---------------------------------------------------------------- мотиви
MOTIFS = ["TACTCCC", "TTCCTTT", "TCTT", "TCTTC", "TTCTCT", "CTCTCT"]
ZONES = [(0, 50), (50, 150), (150, 300), (300, 10 ** 9)]
PYR = set("CT")


def _count_ov(s, m):
    return len(re.findall("(?=" + m + ")", s))


def _runs(s, alpha):
    best = cur = 0
    for ch in s:
        cur = cur + 1 if ch in alpha else 0
        if cur > best:
            best = cur
    return best


def motif_feats(s):
    n = max(len(s), 1)
    out = [1000.0 * _count_ov(s, m) / n for m in MOTIFS]
    out += [sum(c in PYR for c in s) / n, _runs(s, PYR), _runs(s, "T"), _runs(s, "A")]
    for a, b in ZONES:
        sub = s[max(0, n - b): n - a] if n - a > 0 else ""
        L = max(len(sub), 1)
        out += [len(sub), sum(c in PYR for c in sub) / L]
        out += [1000.0 * _count_ov(sub, m) / L for m in ("TCTT", "TTCCTTT", "TACTCCC")]
    return out


# ------------------------------------------------- вторинна структура РНК
MAX_BP_SPAN, WIN, STEP, NQ, MIN_DOM = 150, 50, 10, 16, 30


def have_vienna():
    try:
        import RNA  # noqa: F401
        return True
    except Exception:
        return False


def _pt(ss):
    st, pt = [], [-1] * len(ss)
    for i, c in enumerate(ss):
        if c == "(":
            st.append(i)
        elif c == ")" and st:
            j = st.pop()
            pt[i], pt[j] = j, i
    return pt


def struct_feats(seq):
    """Згортка + шпильки + щільний профіль ΔG + домени DE NOVO з власної згортки."""
    import RNA
    md = RNA.md(); md.max_bp_span = MAX_BP_SPAN
    rna = seq.replace("T", "U"); n = len(rna)
    fc = RNA.fold_compound(rna, md)
    ss, mfe = fc.mfe()

    loops = []
    st = []
    for i, c in enumerate(ss):
        if c == "(":
            st.append(i)
        elif c == ")" and st:
            j = st.pop()
            inner = ss[j + 1:i]
            if "(" not in inner and ")" not in inner:
                loops.append((j, i, i - j - 1))
    if loops:
        sz = np.array([L for _, _, L in loops], float)
        sp = np.array([b - a + 1 for a, b, _ in loops], float)
        hp = [len(loops), sz.mean(), sz.min(), sz.max(), sz.std(), sp.mean(), sp.max()]
    else:
        hp = [0.0] * 7

    w = []
    for i in range(0, max(n - WIN, 0) + 1, STEP):
        sub = rna[i:i + WIN]
        if len(sub) >= 25:
            w.append(RNA.fold_compound(sub, md).mfe()[1] / len(sub))
    w = np.array(w) if w else np.array([mfe / n])
    prof = list(np.quantile(w, np.linspace(0, 1, NQ))) + [w.mean(), w.std(), w[0], w[-1]]

    pt, doms, i = _pt(ss), [], 0
    while i < n:
        if pt[i] > i:
            if pt[i] - i + 1 >= MIN_DOM:
                doms.append((i, pt[i]))
            i = pt[i] + 1
        else:
            i += 1
    if doms:
        lens, dgn, pos3 = [], [], []
        for a, b in doms:
            sub = rna[a:b + 1]; L = len(sub)
            dg = RNA.fold_compound(sub, md).mfe()[1]
            lens.append(L); dgn.append(dg / L); pos3.append((n - 1 - b) / n)
        lens = np.array(lens, float); dgn = np.array(dgn, float); pos3 = np.array(pos3, float)
        k = int(np.argmax(lens))
        dn = [len(doms), lens.sum() / n, lens.mean(), lens.max(),
              dgn.mean(), dgn.min(), dgn.std(),
              float(dgn.mean() - mfe / n), pos3.mean(),
              lens[k] / n, dgn[k], pos3[k]]
    else:
        dn = [0.0] * 12
    return [mfe / n, float(mfe - fc.pf()[1]),
            (ss.count("(") + ss.count(")")) / n] + hp + prof + dn


STRUCT_N = 3 + 7 + (NQ + 4) + 12


# ------------------------------------------------------ Rfam / Infernal
def have_infernal():
    return subprocess.run(["which", "cmscan"], capture_output=True).returncode == 0


def build_cm_db(cm_dir="rfam_cm", cm_file="ires.cm"):
    os.makedirs(cm_dir, exist_ok=True)
    fam = "rfam_family.txt.gz"
    if not os.path.exists(fam):
        urllib.request.urlretrieve(
            "https://ftp.ebi.ac.uk/pub/databases/Rfam/CURRENT/database_files/family.txt.gz", fam)
    accs = []
    with gzip.open(fam, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "IRES" in line:
                accs.append(line.split("\t")[0])
    for a in accs:
        p = f"{cm_dir}/{a}.cm"
        if not os.path.exists(p):
            try:
                urllib.request.urlretrieve(f"https://rfam.org/family/{a}/cm", p)
            except Exception:
                pass
    got = sorted(f for f in os.listdir(cm_dir) if f.endswith(".cm"))
    with open(cm_file, "w") as out:
        for f in got:
            out.write(open(f"{cm_dir}/{f}").read())
    for ext in (".i1f", ".i1i", ".i1m", ".i1p"):
        if os.path.exists(cm_file + ext):
            os.remove(cm_file + ext)
    subprocess.run(["cmpress", cm_file], capture_output=True)
    return cm_file


def cmscan_scores(seqs, guids, fam_cols=None, tag="run", cm_file="ires.cm", n_cpu=None):
    """Повертає DataFrame bit-score (рядки = guid, колонки = родини)."""
    n_cpu = n_cpu or len(os.sched_getaffinity(0))
    fa, tbl = f"{tag}.fa", f"{tag}.tbl"
    with open(fa, "w") as fh:
        for g, s in zip(guids, seqs):
            fh.write(">" + str(g) + "\n" + s + "\n")
    if not os.path.exists(tbl):
        subprocess.run(["cmscan", "--cpu", str(n_cpu), "--rfam", "-E", "100",
                        "--tblout", tbl, "-o", f"{tag}.ali", cm_file, fa],
                       capture_output=True)
    rows = []
    for line in open(tbl):
        if line.startswith("#"):
            continue
        f = line.split(None, 17)
        if len(f) < 17:
            continue
        rows.append({"family": f[0], "guid": str(f[2]), "score": float(f[14])})
    hits = pd.DataFrame(rows)
    idx = [str(g) for g in guids]
    if hits.empty:
        return pd.DataFrame(0.0, index=idx, columns=fam_cols or [])
    bs = hits.pivot_table(index="guid", columns="family", values="score", aggfunc="max")
    if fam_cols is not None:
        bs = bs.reindex(columns=fam_cols)
    return bs.reindex(idx).fillna(0.0)
