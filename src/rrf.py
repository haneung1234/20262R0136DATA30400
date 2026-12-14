"""RRF 결합. BM25 확장 가중치, RRF 가중치, k 를 proxy test-like 의 minimax regret 으로 선택.

사용법: py src/rrf.py --lists bm25,bert,e5 --alphas 0.55,0.6,0.65
"""
import argparse
import csv
import itertools
import json
import os

import numpy as np

from bm25 import Data, build_weights, expansion_matrix, query_matrix, search
from common import OUT, recall_at_k, set_seed, split_train_val
from proxy import W_GRID

ap = argparse.ArgumentParser()
ap.add_argument("--lists", default="bm25,bert,e5")
ap.add_argument("--metric", type=int, default=100, choices=[10, 100])
ap.add_argument("--ks", default="10,30,60,100")
ap.add_argument("--step", type=float, default=0.1, help="RRF 가중치 격자 간격 (목록이 많으면 0.2 로 줄여 시간 절약)")
ap.add_argument("--alphas", default=None, help="alpha 목록 (예: 0.55,0.6,0.65). 기본은 alpha.json 범위")
args = ap.parse_args()
names = args.lists.split(",")
dense = [n for n in names if n != "bm25"]
KS = [int(x) for x in args.ks.split(",")]
other = 10 if args.metric == 100 else 100


def weight_grid(n):
    u = round(1 / args.step)
    for c in itertools.product(range(u + 1), repeat=n):
        if sum(c) == u:
            yield tuple(round(x / u, 4) for x in c)


class Fusion:
    """쿼리별 후보 합집합과 각 목록에서의 순위를 미리 계산해, 설정마다 정답 순위만 빠르게 구한다."""

    def __init__(self, lists, gold):
        nq, n = len(gold), len(lists)
        width = 100 * n
        self.ids = np.full((nq, width), -1, dtype=np.int64)
        self.rank = np.full((n, nq, width), np.inf, dtype=np.float32)
        for q in range(nq):
            u = np.unique(np.concatenate([l[q] for l in lists]))
            self.ids[q, :len(u)] = u
            for r, l in enumerate(lists):
                pos = np.searchsorted(u, l[q])
                self.rank[r, q, pos] = np.arange(1, len(l[q]) + 1)
        self.gold = np.asarray(gold)
        self.gpos = (self.ids == self.gold[:, None])
        self.present = self.gpos.any(axis=1)

    def recall(self, w, k):
        S = np.zeros(self.ids.shape, dtype=np.float64)
        for r, wr in enumerate(w):
            if wr:
                S += wr / (k + self.rank[r])          # inf -> 0
        gs = np.where(self.present, (S * self.gpos).sum(axis=1), np.inf)
        better = (S > gs[:, None]).sum(axis=1) + ((S == gs[:, None]) & (self.ids < self.gold[:, None])
                                                   & (self.ids >= 0)).sum(axis=1)
        return {K: float((self.present & (better < K)).mean()) for K in (10, 100)}


def fuse_topk(lists, w, k, topk=100):
    out = np.empty((len(lists[0]), topk), dtype=np.int64)
    for q in range(len(lists[0])):
        sc = {}
        for l, wr in zip(lists, w):
            if not wr:
                continue
            for rk, d in enumerate(l[q], 1):
                sc[int(d)] = sc.get(int(d), 0.0) + wr / (k + rk)
        out[q] = sorted(sc, key=lambda d: (-sc[d], d))[:topk]
    return out


def score(r):
    return (round(r[args.metric], 4), r[other])


set_seed()
D = Data()
tr_idx, val_idx = split_train_val(D.train)
gold = D.train_gold[val_idx]
A = json.load(open(os.path.join(OUT, "alpha.json")))
alphas = sorted({round(A["alpha_min"], 3), round(A["alpha"], 3), round(A["alpha_max"], 3), 0.5})
if args.alphas:
    alphas = [float(x) for x in args.alphas.split(",")]
n_rot = len(json.load(open(os.path.join(OUT, "proxy_splits.json"))))
load = lambda f: np.load(os.path.join(OUT, f))
print(f"lists={names}  alphas={alphas}  metric=R@{args.metric}")

# 1) 일반 검증 (참고용, 파일이 없으면 건너뜀)
missing = [n for n in names if not os.path.exists(os.path.join(OUT, f"{n}_val_top100.npy"))]
val_lists, val_res = None, {}
if missing:
    print(f"  일반 검증 건너뜀: {missing}_val_top100.npy 없음")
else:
    val_lists = [load(f"{n}_val_top100.npy") for n in names]
    for n, l in zip(names, val_lists):
        print(f"  val single {n:5s}: R@10={recall_at_k(l, gold)[10]:.4f} R@100={recall_at_k(l, gold)[100]:.4f}")
    Fv = Fusion(val_lists, gold)
    val_res = {(w, k): Fv.recall(w, k) for w in weight_grid(len(names)) for k in KS}
    bv = max(val_res, key=lambda c: score(val_res[c]))
    print(f"일반 검증 최적: weights={dict(zip(names, bv[0]))} k={bv[1]}  {val_res[bv]}")

# 2) proxy
dense_proxy = {n: [load(f"{n}_proxy_rot{r}_top100.npy") for r in range(n_rot)] for n in dense}
proxy = {}   # (bm25_w, weights, k) -> {"seen": rec, "unseen": rec}
for bw in W_GRID:
    acc = {}
    for r in range(n_rot):
        for cond in ("seen", "unseen"):
            lists = [load(os.path.join("proxy_bm25", f"rot{r}_w{bw}_{cond}.npy")) if n == "bm25"
                     else dense_proxy[n][r] for n in names]
            F = Fusion(lists, gold)
            for w in weight_grid(len(names)):
                for k in KS:
                    acc.setdefault((w, k), {"seen": [], "unseen": []})[cond].append(F.recall(w, k))
    for (w, k), d in acc.items():
        proxy[(bw, w, k)] = {c: {K: float(np.mean([x[K] for x in d[c]])) for K in (10, 100)} for c in d}
    print(f"  proxy done for bm25 w={bw}", flush=True)


def tl(c, a):
    s, u = proxy[c]["seen"], proxy[c]["unseen"]
    return {K: a * s[K] + (1 - a) * u[K] for K in (10, 100)}


best_at = {a: max(score(tl(c, a)) for c in proxy) for a in alphas}
regret = {c: max(best_at[a][0] - round(tl(c, a)[args.metric], 4) for a in alphas) for c in proxy}
chosen = min(proxy, key=lambda c: (regret[c], tuple(-score(tl(c, a))[1] for a in alphas)))
bw, w, k = chosen
print(f"\n선택: bm25 확장 w={bw}, RRF weights={dict(zip(names, w))}, k={k}  (max regret {regret[chosen]:.4f})")
for a in alphas:
    r = tl(chosen, a)
    print(f"  alpha={a:.3f}: test-like R@10={r[10]:.4f} R@100={r[100]:.4f}  (이 alpha 최적 R@{args.metric}={best_at[a][0]:.4f})")
print(f"  같은 weights/k 의 일반 검증: {val_res.get((w, k))}")

# 3) 테스트 결합
P = json.load(open(os.path.join(OUT, "bm25_params.json"), encoding="utf-8"))["params"]
Qt = query_matrix(D.rev_test, [[i * 5 + j for j in range(5)] for i in range(len(D.test))])
E = expansion_matrix(D.rev_train, {int(D.train_gold[i]): [i * 5 + j for j in range(5)]
                                   for i in range(len(D.train))}, D.n_docs)
bm25_test = search(build_weights(D.fields, P["fw"], P["k1"], P["b"], exp=E, exp_w=bw), Qt, k=100)
test_lists = [bm25_test if n == "bm25" else load(f"{n}_test_top100.npy") for n in names]
fused = fuse_topk(test_lists, w, k)
np.save(os.path.join(OUT, "rrf_test_top100.npy"), fused.astype(np.int32))
if val_lists is not None:
    np.save(os.path.join(OUT, "rrf_val_top100.npy"), fuse_topk(val_lists, w, k).astype(np.int32))

path = os.path.join(OUT, "submission_rrf.csv")
with open(path, "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
    for x, row in zip(D.test, fused[:, :10]):
        wr.writerow([x["query_id"]] + [D.item_ids[j] for j in row])
json.dump({"lists": names, "bm25_w": bw, "weights": w, "k": k, "max_regret": regret[chosen],
           "test_like": {str(a): tl(chosen, a) for a in alphas}, "val": val_res.get((w, k))},
          open(os.path.join(OUT, "rrf_config.json"), "w"), indent=1)
print("saved", path)
