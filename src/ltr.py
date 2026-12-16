"""2단계 재정렬: RRF 후보 top-100 을 LightGBM LambdaRank 로 재정렬.

검증 쿼리의 proxy(seen/unseen)로 학습하고 5-fold out-of-fold 로 평가한다.
사용법: py src/ltr.py --alphas 0.55,0.6,0.65 --a_train 0.5 --suffix v5
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

from bm25 import Data, build_weights, expansion_matrix, query_matrix, search, select_rows
from common import CACHE, OUT, SEED, cached, clean, recall_at_k, set_seed, split_train_val, tokenize
from proxy import load_splits, proxy_inputs

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--a_train", type=float, default=None, help="minimax 선택 대신 이 seen 비율로 최종 모델 학습")
ap.add_argument("--alphas", default=None, help="평가할 alpha 목록 (예: 0.55,0.6,0.65). 기본은 alpha.json 범위")
ap.add_argument("--suffix", default="", help="출력 파일 이름에 붙일 이름 (덮어쓰기 방지)")
ap.add_argument("--no_ce", action="store_true", help="크로스인코더 점수가 있어도 쓰지 않음")
args = ap.parse_args()
SUF = (f"_{args.suffix}" if args.suffix else "") + ("" if args.a_train is None else f"_a{args.a_train}")
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

N_FOLD = 5
A_TRAIN = [0.29, 0.5, 0.6, 0.7]   # 학습 데이터의 seen 그룹 비율 후보 (0.5 = 전부 사용)
LGB_PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05,
                  num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, lambdarank_truncation_level=30, seed=SEED,
                  deterministic=True, force_row_wise=True, verbose=-1)


def fuse(lists, w, k, topk=100):
    """RRF top-k 상품과 점수. 동점은 상품 번호 순 (rrf.fuse_topk 와 동일)."""
    nq = len(lists[0])
    ids = np.empty((nq, topk), np.int64)
    sc = np.empty((nq, topk), np.float32)
    for q in range(nq):
        d = {}
        for l, wr in zip(lists, w):
            if wr:
                for rk, x in enumerate(l[q].tolist(), 1):
                    d[x] = d.get(x, 0.0) + wr / (k + rk)
        top = sorted(d, key=lambda x: (-d[x], x))[:topk]
        ids[q] = top
        sc[q] = [d[x] for x in top]
    return ids, sc


def rank_in(cand, lst):
    """cand 의 각 상품이 lst 에서 몇 위인지 (없으면 len+1)."""
    miss = lst.shape[1] + 1
    out = np.empty(cand.shape, np.float32)
    for q in range(len(cand)):
        pos = {x: i + 1 for i, x in enumerate(lst[q].tolist())}
        out[q] = [pos.get(x, miss) for x in cand[q].tolist()]
    return out


def pair_scores(W, Q, cands, chunk=400):
    """Q 행과 W 의 BM25 점수 중 cands[i] 위치만 뽑는다 (cands 여러 개를 한 번에)."""
    WT = W.T.tocsr()
    outs = [np.empty(c.shape, np.float32) for c in cands]
    for s in range(0, Q.shape[0], chunk):
        S = (Q[s:s + chunk] @ WT).toarray()
        for c, o in zip(cands, outs):
            o[s:s + chunk] = np.take_along_axis(S, c[s:s + chunk], axis=1)
    return outs


_RAW = re.compile(r"[a-z0-9]+")


def _codes(text):
    """모델명(영문+숫자, 3자 이상)과 숫자(2자 이상) 토큰."""
    raw = _RAW.findall(clean(text).lower())
    model = {t for t in raw if len(t) >= 3 and any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t)}
    num = {t for t in raw if t.isdigit() and len(t) >= 2}
    return frozenset(model), frozenset(num)


def _bigrams(toks):
    return frozenset(a + "_" + b for a, b in zip(toks, toks[1:]))


def build_tokens(D):
    items = {"title": [], "tbi": [], "bi": [], "store": [], "model": [], "num": []}
    for c in D.catalog:
        tt = tokenize(c.get("title") or "")
        ft = tokenize(c.get("features") or "")
        m, n = _codes((c.get("title") or "") + " " + (c.get("features") or ""))
        items["title"].append(frozenset(tt))
        items["tbi"].append(_bigrams(tt))
        items["bi"].append(_bigrams(tt) | _bigrams(ft))
        items["store"].append(frozenset(tokenize(c.get("store") or "")))
        items["model"].append(m)
        items["num"].append(n)

    def revs(instances):
        out = {"tok": [], "bi": [], "model": [], "num": []}
        for x in instances:
            for r in x["reviews"]:
                t = tokenize(r["text"])
                m, n = _codes(r["text"])
                out["tok"].append(frozenset(t))
                out["bi"].append(_bigrams(t))
                out["model"].append(m)
                out["num"].append(n)
        return out

    return {"items": items, "train": revs(D.train), "test": revs(D.test)}


LEX_NAMES = ["title_cov", "title_hit", "title_cov_maxrev", "store_cov", "bi_rev_frac", "bi_max", "bi_sum",
             "tbi_rev_frac", "model_hit", "model_rev_frac", "num_hit"]


def lex_feats(cand, qrev, I, R):
    out = np.zeros(cand.shape + (len(LEX_NAMES),), np.float32)
    for q in range(len(cand)):
        rs = qrev[q]
        nr = len(rs)
        rt = [R["tok"][x] for x in rs]
        rb = [R["bi"][x] for x in rs]
        U = frozenset().union(*rt)
        Um = frozenset().union(*[R["model"][x] for x in rs])
        Un = frozenset().union(*[R["num"][x] for x in rs])
        for c, d in enumerate(cand[q].tolist()):
            T = I["title"][d]
            nt = len(T) or 1
            hit = len(T & U)
            S = I["store"][d]
            B = I["bi"][d]
            TB = I["tbi"][d]
            bi = [len(B & b) for b in rb]
            M = I["model"][d]
            out[q, c] = (hit / nt, hit, max(len(T & t) for t in rt) / nt,
                         len(S & U) / len(S) if S else 0.0,
                         sum(v > 0 for v in bi) / nr, max(bi), sum(bi),
                         sum(len(TB & b) > 0 for b in rb) / nr,
                         len(M & Um), sum(len(M & R["model"][x]) > 0 for x in rs) / nr,
                         len(I["num"][d] & Un))
    return out


def build_category(D, tr_idx):
    """학습부만으로 (상품 텍스트 -> 카테고리), (리뷰 -> 카테고리) 로지스틱 회귀."""
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.linear_model import SGDClassifier

    # lbfgs 는 500 클래스에서 너무 느려 SGD 로지스틱 사용
    def clf():
        return SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=15, tol=None, n_jobs=-1, random_state=SEED)

    cats = sorted({x["category_path"] for x in D.train})
    ci = {c: i for i, c in enumerate(cats)}
    y = np.array([ci[x["category_path"]] for x in D.train])
    tr = np.array(tr_idx)

    item_tf = (D.fields["title"] * 2 + D.fields["store"] + D.fields["features"] + D.fields["description"]).tocsr()
    ti = TfidfTransformer(sublinear_tf=True).fit(item_tf)
    Xi = ti.transform(item_tf)
    mi = clf().fit(Xi[D.train_gold[tr]], y[tr])
    P_item = np.zeros((D.n_docs, len(cats)), np.float32)
    P_item[:, mi.classes_] = mi.predict_proba(Xi)

    q_tf = select_rows([[i * 5 + j for j in range(5)] for i in tr_idx], D.rev_train.shape[0]) @ D.rev_train
    tq = TfidfTransformer(sublinear_tf=True).fit(q_tf)
    mq = clf().fit(tq.transform(q_tf), y[tr])
    return {"cats": cats, "y": y, "P_item": P_item, "tq": tq, "mq": mq}


def query_cat(C, rev, q_rows):
    X = C["tq"].transform(select_rows(q_rows, rev.shape[0]) @ rev)
    P = np.zeros((X.shape[0], len(C["cats"])), np.float32)
    P[:, C["mq"].classes_] = C["mq"].predict_proba(X)
    return P


def cat_feats(Pq, cand, item_cat, chunk=200):
    """item_cat: 상품별 실제 카테고리(학습 아이템) 또는 -1 -> 분류기 예측 분포 사용."""
    dot = np.empty(cand.shape, np.float32)
    match = np.empty(cand.shape, np.float32)
    qtop = Pq.argmax(1)
    for s in range(0, len(cand), chunk):
        c = cand[s:s + chunk]
        Pi = C_GLOBAL["P_item"][c]
        d = np.einsum("qk,qck->qc", Pq[s:s + chunk], Pi)
        known = item_cat[c]
        kd = np.take_along_axis(Pq[s:s + chunk], np.maximum(known, 0), axis=1)
        dot[s:s + chunk] = np.where(known >= 0, kd, d)
        itop = np.where(known >= 0, known, Pi.argmax(2))
        match[s:s + chunk] = itop == qtop[s:s + chunk, None]
    return dot, match


def review_sim(Tq, q_rows, groups, cand):
    """쿼리 리뷰와 후보 상품에 붙은 학습 리뷰의 TF-IDF 코사인 (중심 벡터, 리뷰별 최대의 평균)."""
    from sklearn.preprocessing import normalize
    Ic = normalize(expansion_matrix(T_REV, groups, D.n_docs))
    Qc = normalize(select_rows(q_rows, Tq.shape[0]) @ Tq)
    cen = np.zeros(cand.shape, np.float32)
    mm = np.zeros(cand.shape, np.float32)
    for q in range(len(cand)):
        c = cand[q]
        cen[q] = (Ic[c] @ Qc[q].T).toarray().ravel()
        rows, owner = [], []
        for j, d in enumerate(c.tolist()):
            g = groups.get(d)
            if g:
                rows.extend(g)
                owner.extend([j] * len(g))
        if rows:
            S = (Tq[q_rows[q]] @ T_REV[rows].T).toarray()
            mx = np.zeros((len(c), len(q_rows[q])), np.float32)
            np.maximum.at(mx, np.array(owner), S.T)
            mm[q] = mx.mean(1)
    return cen, mm


YEAR_MS = 1000 * 3600 * 24 * 365.25
META_KEYS = ("t", "rating", "helpful", "verified", "length")


def review_meta(instances):
    """리뷰 행 순서(i*5+j)대로 메타데이터 배열."""
    rs = [r for x in instances for r in x["reviews"]]
    return {"t": np.array([r["timestamp"] / YEAR_MS for r in rs]),
            "rating": np.array([r["rating"] for r in rs], float),
            "helpful": np.log1p(np.array([r["helpful_vote"] for r in rs], float)),
            "verified": np.array([float(r["verified_purchase"]) for r in rs]),
            "length": np.log1p(np.array([len(r["text"]) for r in rs], float))}


def item_meta(groups, n_docs, width=5):
    """상품마다 붙은 학습 리뷰의 메타데이터 (n_docs, width), 없으면 NaN."""
    out = {k: np.full((n_docs, width), np.nan, np.float32) for k in META_KEYS}
    for d, g in groups.items():
        for k in META_KEYS:
            out[k][d, :len(g)] = META_TRAIN[k][g]
    return out


DAY = 1 / 365.25
META_NAMES = [
    "gap_min_logd", "gap_nearest_logd", "near_90d_frac", "near_1y_frac", "span_overlap", "span_logratio",
    "cat_time_gap",
    "rating_hist_l1", "rating_std_diff", "low_star_diff",
    "helpful_max_diff", "verified_agree", "length_logratio",
    "q_span_logd", "q_rating_std", "q_verified_share"]


def meta_feats(Mq, q_rows, IM, cand, cand_cat, chunk=1000):
    """쿼리 리뷰와 후보 상품에 붙은 학습 리뷰의 메타데이터 비교 (학습 리뷰가 없으면 NaN)."""
    import warnings
    q = {k: np.array([Mq[k][r] for r in q_rows], np.float32) for k in META_KEYS}
    out = np.empty(cand.shape + (len(META_NAMES),), np.float32)
    rep = lambda v, n: np.repeat(v[:, None], n, axis=1)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(0, len(cand), chunk):
            c = cand[s:s + chunk]
            K = c.shape[1]
            I = {k: IM[k][c] for k in META_KEYS}
            has = ~np.isnan(I["t"][:, :, :1])[..., 0]                                # 학습 리뷰가 있는 후보
            tq = q["t"][s:s + chunk]
            gap = np.abs(tq[:, None, :, None] - I["t"][:, :, None, :])
            nearest = np.nanmin(gap, axis=3)                                          # 쿼리 리뷰별 최근접
            logd = lambda y: np.log1p(y / DAY)
            qlo, qhi = tq.min(1)[:, None], tq.max(1)[:, None]
            ilo, ihi = np.nanmin(I["t"], 2), np.nanmax(I["t"], 2)
            pad = 30 * DAY
            inter = np.clip(np.minimum(qhi, ihi) - np.maximum(qlo, ilo) + 2 * pad, 0, None)
            union = np.maximum(qhi, ihi) - np.minimum(qlo, ilo) + 2 * pad
            cat_gap = np.abs(np.median(tq, 1)[:, None] - CAT_TMED[cand_cat[s:s + chunk]])

            def hist(r):
                return np.stack([np.nanmean(np.where(np.isnan(r), np.nan, r == v), -1) for v in range(1, 6)], -1)
            hq = hist(q["rating"][s:s + chunk])[:, None, :]
            hi = hist(I["rating"])
            vq = q["verified"][s:s + chunk]
            agree = np.nanmean(np.where(np.isnan(I["verified"][:, :, None, :]), np.nan,
                                        vq[:, None, :, None] == I["verified"][:, :, None, :]), axis=(2, 3))
            F = [logd(np.nanmin(nearest, 2)), np.mean(logd(nearest), 2),
                 np.mean(nearest <= 90 * DAY, 2), np.mean(nearest <= 1.0, 2),
                 inter / union, np.log1p((qhi - qlo) / DAY) - np.log1p((ihi - ilo) / DAY),
                 cat_gap,
                 np.abs(hq - hi).sum(-1), np.abs(q["rating"][s:s + chunk].std(1)[:, None] - np.nanstd(I["rating"], 2)),
                 np.abs((q["rating"][s:s + chunk] <= 3).mean(1)[:, None] - np.nanmean(np.where(
                     np.isnan(I["rating"]), np.nan, I["rating"] <= 3), 2)),
                 np.abs(q["helpful"][s:s + chunk].max(1)[:, None] - np.nanmax(I["helpful"], 2)),
                 agree,
                 q["length"][s:s + chunk].mean(1)[:, None] - np.nanmean(I["length"], 2),
                 rep(np.log1p((tq.max(1) - tq.min(1)) / DAY), K), rep(q["rating"][s:s + chunk].std(1), K),
                 rep(vq.mean(1), K)]
            F = [np.where(has, f, np.nan) if i not in (6, 13, 14, 15) else f for i, f in enumerate(F)]
            out[s:s + chunk] = np.stack(F, axis=2)
    return out


FEAT_NAMES = None


def features(D, P, cfg, *, Q, Qr, n_rev, cand, rrf_sc, lists, W_exp, W_noexp, W_field, item_known,
             item_cat, Pq, qrev, R, tok, Tq, groups, Mq):
    """한 조건(쿼리 집합 + 후보 + 확장 상태)의 (nq,100,F) 특징."""
    global FEAT_NAMES
    names, F = [], []
    for n, l in zip(cfg["lists"], lists):
        names.append(f"rank_{n}")
        F.append(rank_in(cand, l))
    names += ["rrf_score", "rrf_rank"]
    F += [rrf_sc * 100, np.tile(np.arange(1, cand.shape[1] + 1, dtype=np.float32), (len(cand), 1))]

    s_exp, = pair_scores(W_exp, Q, [cand])
    s_no, = pair_scores(W_noexp, Q, [cand])
    names += ["bm25_exp", "bm25_noexp", "bm25_gain", "bm25_exp_rel", "bm25_noexp_rel"]
    F += [s_exp, s_no, s_exp - s_no, s_exp / (s_exp.max(1, keepdims=True) + 1e-6),
          s_no / (s_no.max(1, keepdims=True) + 1e-6)]
    for f, Wf in W_field.items():
        names.append(f"f_{f}")
        F.append(pair_scores(Wf, Q, [cand])[0])

    sr, = pair_scores(W_noexp, Qr, [np.repeat(cand, n_rev, axis=0)])
    sr = sr.reshape(len(cand), n_rev, -1)
    rk = np.argsort(np.argsort(-sr, axis=2, kind="stable"), axis=2)
    names += ["rev_max", "rev_mean", "rev_min", "rev_top10_frac"]
    F += [sr.max(1), sr.mean(1), sr.min(1), (rk < 10).mean(1).astype(np.float32)]

    dot, match = cat_feats(Pq, cand, item_cat)
    names += ["known", "cat_dot", "cat_match", "title_len", "desc_empty", "n_rev"]
    F += [item_known[cand].astype(np.float32), dot, match, ITEM_TITLE_LEN[cand], ITEM_DESC_EMPTY[cand],
          np.full(cand.shape, n_rev, np.float32)]

    cen, mm = review_sim(Tq, qrev, groups, cand)
    names += ["rr_cen", "rr_meanmax"]
    F += [cen, mm]

    X = np.concatenate([np.stack(F, axis=2), lex_feats(cand, qrev, tok["items"], R),
                        meta_feats(Mq, qrev, item_meta(groups, D.n_docs), cand,
                                   np.where(item_cat[cand] >= 0, item_cat[cand], ITEM_PRED_CAT[cand]))], axis=2)
    names += LEX_NAMES + META_NAMES
    FEAT_NAMES = names
    return X.astype(np.float32)


set_seed()
D = Data()
tr_idx, val_idx, splits = load_splits(D)
gold = D.train_gold[val_idx]
cfg = json.load(open(os.path.join(OUT, "rrf_config.json")))
P = json.load(open(os.path.join(OUT, "bm25_params.json"), encoding="utf-8"))["params"]
A = json.load(open(os.path.join(OUT, "alpha.json")))
alphas = sorted({round(A["alpha_min"], 3), round(A["alpha"], 3), round(A["alpha_max"], 3), 0.5})
if args.alphas:
    alphas = [float(x) for x in args.alphas.split(",")]
bw, rw, rk_ = cfg["bm25_w"], cfg["weights"], cfg["k"]
tag = "_".join(cfg["lists"]) + f"_w{bw}_" + "_".join(map(str, rw)) + f"_k{rk_}_v4"   # 설정/특징 버전이 바뀌면 캐시 새로
log(f"RRF 설정: lists={cfg['lists']} bm25_w={bw} weights={rw} k={rk_}  alphas={alphas}")

tok = cached("ltr_tokens", lambda: build_tokens(D))
log("토큰 준비 완료")
C_GLOBAL = cached(f"ltr_category_{len(tr_idx)}", lambda: build_category(D, tr_idx))
log("카테고리 분류기 준비 완료")
META_TRAIN, META_TEST = review_meta(D.train), review_meta(D.test)
ITEM_PRED_CAT = C_GLOBAL["P_item"].argmax(1)
_cat_t = {}
for i in tr_idx:                                   # 카테고리별 리뷰 시점 중앙값 (학습부 리뷰만)
    _cat_t.setdefault(int(C_GLOBAL["y"][i]), []).extend(META_TRAIN["t"][i * 5:i * 5 + 5])
CAT_TMED = np.array([np.median(_cat_t.get(k, [np.nan])) for k in range(len(C_GLOBAL["cats"]))], np.float32)
ITEM_TITLE_LEN = np.array([len(t) for t in tok["items"]["title"]], np.float32)
ITEM_DESC_EMPTY = np.array([not (c.get("description") or "").strip() for c in D.catalog], np.float32)
y_cat = C_GLOBAL["y"]

W_noexp = build_weights(D.fields, P["fw"], P["k1"], P["b"])
from sklearn.feature_extraction.text import TfidfTransformer
_tt = TfidfTransformer(sublinear_tf=True).fit(D.rev_train)
T_REV = _tt.transform(D.rev_train).tocsr()          # 학습 리뷰 TF-IDF
T_TEST = _tt.transform(D.rev_test).tocsr()
W_field = {f: build_weights(D.fields, {f: 1}, P["k1"], P["b"]) for f in ("title", "store", "features", "description")}
load = lambda f: np.load(os.path.join(OUT, f))
dense = [n for n in cfg["lists"] if n != "bm25"]


def proxy_part():
    Xs, ys, meta = [], [], []
    for r, rot in enumerate(splits):
        q_rows, unseen, seen = proxy_inputs(D, rot)
        n_rev = len(q_rows[0])
        Q = query_matrix(D.rev_train, q_rows)
        Qr = query_matrix(D.rev_train, [[x] for g in q_rows for x in g])
        Pq = query_cat(C_GLOBAL, D.rev_train, q_rows)
        dl = {n: load(f"{n}_proxy_rot{r}_top100.npy") for n in dense}
        for ci, (cond, groups) in enumerate((("seen", seen), ("unseen", unseen))):
            lists = [load(os.path.join("proxy_bm25", f"rot{r}_w{bw}_{cond}.npy")) if n == "bm25" else dl[n]
                     for n in cfg["lists"]]
            cand, sc = fuse(lists, rw, rk_)
            known = np.zeros(D.n_docs, bool)
            known[list(groups)] = True
            item_cat = np.full(D.n_docs, -1)
            idx = [i for i in range(len(D.train)) if known[D.train_gold[i]]]
            item_cat[D.train_gold[idx]] = y_cat[idx]
            W_exp = build_weights(D.fields, P["fw"], P["k1"], P["b"],
                                  exp=expansion_matrix(D.rev_train, groups, D.n_docs), exp_w=bw)
            X = features(D, P, cfg, Q=Q, Qr=Qr, n_rev=n_rev, cand=cand, rrf_sc=sc, lists=lists, W_exp=W_exp,
                         W_noexp=W_noexp, W_field=W_field, item_known=known, item_cat=item_cat, Pq=Pq,
                         qrev=q_rows, R=tok["train"], tok=tok, Tq=T_REV, groups=groups, Mq=META_TRAIN)
            Xs.append((X, cand))
            ys.append((cand == gold[:, None]).astype(np.float32))
            meta.append(np.stack([np.arange(len(gold)), np.full(len(gold), r), np.full(len(gold), ci)], 1))
            log(f"proxy rot{r} {cond}: 특징 {X.shape}, 후보 R@10={recall_at_k(cand, gold)[10]:.4f} "
                f"R@100={recall_at_k(cand, gold)[100]:.4f}")
    return {"X": np.concatenate([x for x, _ in Xs]), "cand": np.concatenate([c for _, c in Xs]),
            "y": np.concatenate(ys), "meta": np.concatenate(meta), "names": FEAT_NAMES}


def test_part():
    q_rows = [[i * 5 + j for j in range(5)] for i in range(len(D.test))]
    Q = query_matrix(D.rev_test, q_rows)
    Qr = query_matrix(D.rev_test, [[x] for g in q_rows for x in g])
    Pq = query_cat(C_GLOBAL, D.rev_test, q_rows)
    groups = {int(D.train_gold[i]): [i * 5 + j for j in range(5)] for i in range(len(D.train))}
    W_exp = build_weights(D.fields, P["fw"], P["k1"], P["b"],
                          exp=expansion_matrix(D.rev_train, groups, D.n_docs), exp_w=bw)
    lists = [search(W_exp, Q, k=100) if n == "bm25" else load(f"{n}_test_top100.npy") for n in cfg["lists"]]
    cand, sc = fuse(lists, rw, rk_)
    ref = os.path.join(OUT, "rrf_test_top100.npy")
    if os.path.exists(ref):
        log(f"rrf_test_top100 과 후보 일치율: {(np.load(ref) == cand).mean():.4f}")
    known = np.zeros(D.n_docs, bool)
    known[D.train_gold] = True
    item_cat = np.full(D.n_docs, -1)
    item_cat[D.train_gold] = y_cat
    X = features(D, P, cfg, Q=Q, Qr=Qr, n_rev=5, cand=cand, rrf_sc=sc, lists=lists, W_exp=W_exp,
                 W_noexp=W_noexp, W_field=W_field, item_known=known, item_cat=item_cat, Pq=Pq,
                 qrev=q_rows, R=tok["test"], tok=tok, Tq=T_TEST, groups=groups, Mq=META_TEST)
    return {"X": X, "cand": cand, "names": FEAT_NAMES}


def npz_cached(name, fn):
    path = os.path.join(CACHE, name + ".npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {k: (z[k].tolist() if k == "names" else z[k]) for k in z.files}
    d = fn()
    np.savez(path, **{k: (np.array(v, dtype=object) if k == "names" else v) for k, v in d.items()})
    return d


PX = npz_cached(f"ltr_proxy_{tag}", proxy_part)


# 스토어/카테고리 단위 리뷰 시점 분포 (후보 자신의 리뷰는 제외, leave-one-out)
N_BINS = 300                                        # 2000~2024 월 단위
STORE_ID = np.unique([c.get("store") or "" for c in D.catalog], return_inverse=True)[1]
N_STORE = STORE_ID.max() + 1
N_CAT = len(C_GLOBAL["cats"])
TPOOL_NAMES = ["store_items_log", "store_frac_3m", "store_frac_1y", "store_tgap",
               "cat_frac_3m", "cat_frac_1y", "store_minus_cat_1y"]


def tbin(t):
    return np.clip(np.floor((np.asarray(t) - 30.0) * 12), 0, N_BINS - 1).astype(np.int64)


def time_pools(groups, item_cat):
    Hs = np.zeros((N_STORE, N_BINS), np.float32)
    Hc = np.zeros((N_CAT, N_BINS), np.float32)
    n_items = np.zeros(N_STORE, np.float32)
    t_sum = np.zeros(N_STORE)
    for d, g in groups.items():
        t = META_TRAIN["t"][g]
        b = tbin(t)
        np.add.at(Hs[STORE_ID[d]], b, 1)
        np.add.at(Hc[item_cat[d]], b, 1)
        n_items[STORE_ID[d]] += 1
        t_sum[STORE_ID[d]] += t.sum()
    cum = lambda H: np.concatenate([np.zeros((len(H), 1), np.float32), np.cumsum(H, 1)], 1)
    return cum(Hs), cum(Hc), n_items, t_sum


def tpool_feats(Mq, q_rows, groups, item_cat, cand, chunk=1000):
    CHs, CHc, n_items, t_sum = time_pools(groups, item_cat)
    IMt = item_meta(groups, D.n_docs)["t"]
    qt = np.array([Mq["t"][r] for r in q_rows])
    qb = tbin(qt)
    ccat = np.where(item_cat >= 0, item_cat, ITEM_PRED_CAT)
    out = np.empty(cand.shape + (len(TPOOL_NAMES),), np.float32)
    with np.errstate(all="ignore"):
        for s0 in range(0, len(cand), chunk):
            c = cand[s0:s0 + chunk]
            st, ct = STORE_ID[c], ccat[c]
            ot = IMt[c]                                                          # 후보 자신의 리뷰
            has = ~np.isnan(ot)
            ob = np.where(has, tbin(np.nan_to_num(ot)), -10 ** 6)
            own_n = has.sum(2)
            b = qb[s0:s0 + chunk]

            def frac(CH, pool, w):
                lo, hi = np.clip(b - w, 0, N_BINS - 1), np.clip(b + w, 0, N_BINS - 1)
                inw = CH[pool[..., None], hi[:, None, :] + 1] - CH[pool[..., None], lo[:, None, :]]
                own = (np.abs(ob[:, :, None, :] - b[:, None, :, None]) <= w).sum(3)
                tot = CH[pool, -1] - own_n
                return np.where(tot > 0, (inw - own).mean(2) / tot, np.nan)

            s3, s12 = frac(CHs, st, 3), frac(CHs, st, 12)
            c3, c12 = frac(CHc, ct, 3), frac(CHc, ct, 12)
            tot_s = CHs[st, -1] - own_n
            mean_s = np.where(tot_s > 0, (t_sum[st] - np.nansum(ot, 2)) / np.maximum(tot_s, 1), np.nan)
            out[s0:s0 + chunk] = np.stack([
                np.log1p(n_items[st] - (own_n > 0)), s3, s12,
                np.abs(np.median(qt[s0:s0 + chunk], 1)[:, None] - mean_s), c3, c12, s12 - c12], axis=2)
    return out


def proxy_tpool():
    outs = []
    for r, rot in enumerate(splits):
        q_rows, unseen, seen = proxy_inputs(D, rot)
        for ci, (cond, groups) in enumerate((("seen", seen), ("unseen", unseen))):
            item_cat = np.full(D.n_docs, -1)
            idx = [i for i in range(len(D.train)) if int(D.train_gold[i]) in groups]
            item_cat[D.train_gold[idx]] = y_cat[idx]
            blk = (PX["meta"][:, 1] == r) & (PX["meta"][:, 2] == ci)
            outs.append(tpool_feats(META_TRAIN, q_rows, groups, item_cat, PX["cand"][blk]))
            log(f"tpool proxy rot{r} {cond}")
    return {"X": np.concatenate(outs)}


def test_tpool():
    q_rows = [[i * 5 + j for j in range(5)] for i in range(len(D.test))]
    groups = {int(D.train_gold[i]): [i * 5 + j for j in range(5)] for i in range(len(D.train))}
    item_cat = np.full(D.n_docs, -1)
    item_cat[D.train_gold] = y_cat
    return {"X": tpool_feats(META_TEST, q_rows, groups, item_cat, TX["cand"])}


def add_tpool(Z, name, fn):
    E = npz_cached(name, fn)["X"]
    Z["X"] = np.concatenate([Z["X"], E], axis=2)
    Z["names"] = list(Z["names"]) + TPOOL_NAMES
    return Z


PX = add_tpool(PX, f"ltr_proxy_{tag}_tpool", proxy_tpool)

CTAG = "_".join(cfg["lists"]) + f"_w{bw}_" + "_".join(map(str, rw)) + f"_k{rk_}"
CE_PATH = os.path.join(OUT, f"ce_scores_{CTAG}.npz")
CE_NAMES = ["ce_max", "ce_mean", "ce_top2", "ce_mean_z", "ce_mean_rank", "ce_max_rank"]
USE_CE = os.path.exists(CE_PATH) and not args.no_ce
log(f"크로스인코더 점수: {'사용 ' + CE_PATH if USE_CE else '없음/사용 안 함'}")


def add_ce(Z, part):
    if not USE_CE:
        return Z
    z = np.load(CE_PATH)
    assert (z[f"{part}_cand"] == Z["cand"]).all(), f"{part} 후보가 크로스인코더 채점 대상과 다름"
    S = z[part]
    assert not np.isnan(S).any(), f"{part} 크로스인코더 점수에 빈 값"
    m = S[:, :, 1]
    zsc = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)
    rk = lambda v: np.argsort(np.argsort(-v, 1, kind="stable"), 1).astype(np.float32) + 1
    E = np.concatenate([S, np.stack([zsc, rk(m), rk(S[:, :, 0])], 2)], 2).astype(np.float32)
    Z["X"] = np.concatenate([Z["X"], E], axis=2)
    Z["names"] = list(Z["names"]) + CE_NAMES
    return Z


PX = add_ce(PX, "proxy")
log(f"proxy 특징 {PX['X'].shape}")

# 쿼리 카테고리 분류기 자체 정확도 (참고)
qtop = query_cat(C_GLOBAL, D.rev_train, [[i * 5 + j for j in range(5)] for i in val_idx]).argmax(1)
log(f"리뷰->카테고리 분류 정확도(검증, 리뷰 5개): {(qtop == y_cat[val_idx]).mean():.4f}")

import lightgbm as lgb

X, Y, M, CAND = PX["X"], PX["y"], PX["meta"], PX["cand"]
NAMES = PX["names"]
n_grp, K, nf = X.shape
fold_of = np.random.RandomState(SEED).permutation(len(gold)) % N_FOLD   # 검증 쿼리 단위 fold


def pick_groups(g, a_train, rng):
    """seen 비율이 a_train 이 되도록 샘플: a<0.5 면 seen 을 a/(1-a), a>0.5 면 unseen 을 (1-a)/a 비율로."""
    keep = Y[g].sum(1) > 0                                    # 정답 없는 그룹은 학습 신호 없음
    seen = M[g, 2] == 0
    u = rng.rand(len(g))
    if a_train < 0.5:
        keep &= ~seen | (u < a_train / (1 - a_train))
    elif a_train > 0.5:
        keep &= seen | (u < (1 - a_train) / a_train)
    return g[keep]


def to_lgb(g):
    return lgb.Dataset(X[g].reshape(-1, nf), Y[g].reshape(-1), group=np.full(len(g), K),
                       feature_name=NAMES, free_raw_data=True)


def eval_scores(S):
    """그룹별 점수 -> (회전 평균) seen/unseen R@10, R@100 은 후보 집합이라 불변."""
    order = np.argsort(-S, axis=1, kind="stable")
    top = np.take_along_axis(CAND, order, axis=1)
    res = {}
    for ci, cond in enumerate(("seen", "unseen")):
        r10 = [recall_at_k(top[(M[:, 1] == r) & (M[:, 2] == ci)], gold, ks=(1, 10))
               for r in range(len(splits))]
        res[cond] = {k: float(np.mean([x[k] for x in r10])) for k in (1, 10)}
    return res


def tl(res, a, k=10):
    return a * res["seen"][k] + (1 - a) * res["unseen"][k]


base = eval_scores(-np.tile(np.arange(K, dtype=np.float32), (n_grp, 1)))
log("RRF 후보 순서 그대로: " + "  ".join(f"a={a}: R@10={tl(base, a):.4f}" for a in alphas)
    + f"  (seen {base['seen'][10]:.4f} / unseen {base['unseen'][10]:.4f})")

runs, oofs = {}, {}
for a_train in A_TRAIN:
    rng = np.random.RandomState(SEED)
    oof = np.zeros((n_grp, K), np.float32)
    iters = []
    for f in range(N_FOLD):
        va = np.where(fold_of[M[:, 0]] == f)[0]
        tr = pick_groups(np.where(fold_of[M[:, 0]] != f)[0], a_train, rng)
        vv = va[Y[va].sum(1) > 0]
        bst = lgb.train(LGB_PARAMS, to_lgb(tr), num_boost_round=2000, valid_sets=[to_lgb(vv)],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        iters.append(bst.best_iteration)
        oof[va] = bst.predict(X[va].reshape(-1, nf), num_iteration=bst.best_iteration).reshape(-1, K)
    res = eval_scores(oof)
    runs[a_train] = {"res": res, "iters": iters}
    oofs[a_train] = oof
    log(f"a_train={a_train}: iters={iters}  seen R@10={res['seen'][10]:.4f} unseen R@10={res['unseen'][10]:.4f}  "
        + "  ".join(f"a={a}: {tl(res, a):.4f}" for a in alphas))

best_at = {a: max(tl(v["res"], a) for v in runs.values()) for a in alphas}
regret = {t: max(best_at[a] - tl(v["res"], a) for a in alphas) for t, v in runs.items()}
a_sel = min(runs, key=lambda t: regret[t]) if args.a_train is None else args.a_train
n_iter = int(np.mean(runs[a_sel]["iters"]) * 1.1)
log(f"선택 a_train={a_sel} (max regret {regret[a_sel]:.4f}), 최종 라운드 {n_iter}")
np.savez(os.path.join(OUT, f"ltr_oof{SUF}.npz"), oof=oofs[a_sel], cand=CAND, meta=M)   # 사례 분석용 검증 예측

# 최종 모델: 검증 쿼리 전체
final = lgb.train(LGB_PARAMS, to_lgb(pick_groups(np.arange(n_grp), a_sel, np.random.RandomState(SEED))),
                  num_boost_round=n_iter)
imp = sorted(zip(NAMES, final.feature_importance("gain")), key=lambda x: -x[1])
log("특징 중요도(gain) 상위: " + ", ".join(f"{n}={v / sum(x for _, x in imp):.3f}" for n, v in imp[:15]))
with open(os.path.join(OUT, f"ltr_model{SUF}.txt"), "w", encoding="utf-8") as f:   # LightGBM 은 한글 경로에 못 씀
    f.write(final.model_to_string())

TX = npz_cached(f"ltr_test_{tag}", test_part)
TX = add_tpool(TX, f"ltr_test_{tag}_tpool", test_tpool)
TX = add_ce(TX, "test")
log(f"test 특징 {TX['X'].shape}")
assert TX["names"] == NAMES
St = final.predict(TX["X"].reshape(-1, nf)).reshape(-1, K)
top = np.take_along_axis(TX["cand"], np.argsort(-St, axis=1, kind="stable"), axis=1)
np.save(os.path.join(OUT, f"ltr_test_top100{SUF}.npy"), top.astype(np.int32))
print(f"테스트 top-1 중 학습 아이템 비율: {np.isin(top[:, 0], D.train_gold).mean():.3f} "
      f"(RRF: {np.isin(TX['cand'][:, 0], D.train_gold).mean():.3f})")

path = os.path.join(OUT, f"submission_ltr{SUF}.csv")
with open(path, "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
    for x, row in zip(D.test, top[:, :10]):
        wr.writerow([x["query_id"]] + [D.item_ids[j] for j in row])
json.dump({"rrf": cfg, "a_train": a_sel, "n_iter": n_iter, "params": LGB_PARAMS, "features": NAMES,
           "baseline": base, "runs": {str(t): v for t, v in runs.items()},
           "test_like": {str(a): {"ltr": tl(runs[a_sel]["res"], a), "rrf": tl(base, a)} for a in alphas},
           "importance": {n: float(v) for n, v in imp}},
          open(os.path.join(OUT, f"ltr_config{SUF}.json"), "w"), indent=1, ensure_ascii=False)
log(f"saved {path}")
