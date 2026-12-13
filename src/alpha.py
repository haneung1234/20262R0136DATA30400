"""테스트 정답 중 학습 상품 비율 alpha 추정.

alpha = (p - (1 - acc) * rho) / acc  (p: 테스트 top-1 이 학습 상품인 비율, acc/rho: 검증에서 측정)
"""
import json
import os

import numpy as np

from bm25 import Data, build_weights, query_matrix, search
from common import OUT, set_seed, split_train_val

set_seed()
D = Data()
P = json.load(open(os.path.join(OUT, "bm25_params.json"), encoding="utf-8"))["params"]
W = build_weights(D.fields, P["fw"], P["k1"], P["b"])

_, val_idx = split_train_val(D.train)
train_items = np.zeros(D.n_docs, dtype=bool)
train_items[D.train_gold] = True


def margin(scores):
    """쿼리별 top-100 점수를 z-점수로 바꾼 뒤 1등-2등 차이."""
    sd = scores.std(axis=1) + 1e-9
    return (scores[:, 0] - scores[:, 1]) / sd


Qv = query_matrix(D.rev_train, [[i * 5 + j for j in range(5)] for i in val_idx])
tv, sv = search(W, Qv, k=100, return_scores=True)
gv = D.train_gold[val_idx]
mv = margin(sv)

Qt = query_matrix(D.rev_test, [[i * 5 + j for j in range(5)] for i in range(len(D.test))])
tt, st = search(W, Qt, k=100, return_scores=True)
mt = margin(st)

rows = []
for q in [0.0, 0.25, 0.5, 0.75, 0.9]:              # 확신도 하위 q 비율을 버림
    thr = float(np.quantile(mv, q))
    sel_v = mv >= thr
    correct = tv[sel_v, 0] == gv[sel_v]
    acc = correct.mean()
    rho = train_items[tv[sel_v, 0][~correct]].mean()
    sel_t = mt >= thr
    p = train_items[tt[sel_t, 0]].mean()
    alpha = (p - (1 - acc) * rho) / acc
    rows.append(dict(drop_quantile=q, margin_thr=thr, n_val=int(sel_v.sum()), n_test=int(sel_t.sum()),
                     acc=float(acc), rho=float(rho), p_test=float(p), alpha=float(alpha)))
    print(f"drop<{q:.2f} thr={thr:.2f}  val n={sel_v.sum():5d} acc={acc:.3f} rho={rho:.3f} | "
          f"test n={sel_t.sum():5d} p={p:.3f}  -> alpha={alpha:.3f}")

# 추정이 확신도 구간에 따라 흔들려 범위로 저장
alphas = [r["alpha"] for r in rows]
alpha = float(np.median(alphas))
print(f"alpha range = [{min(alphas):.3f}, {max(alphas):.3f}], median = {alpha:.3f}")
json.dump({"alpha": alpha, "alpha_min": min(alphas), "alpha_max": max(alphas), "rows": rows}, open(os.path.join(OUT, "alpha.json"), "w"), indent=1)
