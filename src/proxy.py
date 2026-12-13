"""seen/unseen proxy 평가와 BM25 확장 가중치 선택.

같은 3-리뷰 검증 쿼리를 seen(정답 상품에 남은 리뷰 2개 부착)/unseen 두 조건으로 평가하고,
test-like = alpha * seen + (1 - alpha) * unseen 으로 고른다.
"""
import json
import os
import random

import numpy as np

from bm25 import Data, build_weights, expansion_matrix, query_matrix, search
from common import OUT, SEED, recall_at_k, set_seed, split_train_val

N_ROT = 3
N_HELD = 2                       # 상품 쪽에 붙이는 리뷰 수 (나머지 3개는 쿼리)
W_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def make_splits(n_train, val_idx, tr_idx, n_rot=N_ROT):
    """회전별: 검증 쿼리의 (쿼리 리뷰 3개, 붙일 리뷰 2개), 학습부 상품에 붙일 리뷰 2개 (리뷰 번호 0~4)."""
    splits = []
    for r in range(n_rot):
        rng = random.Random(SEED * 1000 + r)
        val_held = {i: sorted(rng.sample(range(5), N_HELD)) for i in val_idx}
        tr_attach = {i: sorted(rng.sample(range(5), N_HELD)) for i in tr_idx}
        splits.append({"val_held": val_held, "train_attach": tr_attach})
    return splits


def load_splits(D):
    path = os.path.join(OUT, "proxy_splits.json")
    tr_idx, val_idx = split_train_val(D.train)
    if not os.path.exists(path):
        s = make_splits(len(D.train), val_idx, tr_idx)
        json.dump([{k: {str(i): v for i, v in d.items()} for k, d in x.items()} for x in s],
                  open(path, "w"), indent=0)
    raw = json.load(open(path))
    return tr_idx, val_idx, [{k: {int(i): v for i, v in d.items()} for k, d in x.items()} for x in raw]


def proxy_inputs(D, rot):
    """한 회전의 (검증 쿼리 리뷰 행, unseen 확장 묶음, seen 확장 묶음)."""
    held = rot["val_held"]
    q_rows = [[i * 5 + j for j in range(5) if j not in held[i]] for i in sorted(held)]
    unseen = {int(D.train_gold[i]): [i * 5 + j for j in js] for i, js in rot["train_attach"].items()}
    seen = dict(unseen)
    for i, js in held.items():
        seen[int(D.train_gold[i])] = [i * 5 + j for j in js]
    return q_rows, unseen, seen


def test_like(rs, ru, alpha):
    return {k: alpha * rs[k] + (1 - alpha) * ru[k] for k in rs}


def main():
    set_seed()
    D = Data()
    P = json.load(open(os.path.join(OUT, "bm25_params.json"), encoding="utf-8"))["params"]
    A = json.load(open(os.path.join(OUT, "alpha.json")))
    alpha = A["alpha"]
    alphas = sorted({round(A["alpha_min"], 3), round(alpha, 3), round(A["alpha_max"], 3), 0.5})
    tr_idx, val_idx, splits = load_splits(D)
    gold = D.train_gold[val_idx]
    save_dir = os.path.join(OUT, "proxy_bm25")
    os.makedirs(save_dir, exist_ok=True)
    print(f"alpha={alpha:.3f}  params={P}")

    results = {w: {"seen": [], "unseen": []} for w in W_GRID}
    for r, rot in enumerate(splits):
        q_rows, unseen, seen = proxy_inputs(D, rot)
        Q = query_matrix(D.rev_train, q_rows)
        E = {"unseen": expansion_matrix(D.rev_train, unseen, D.n_docs),
             "seen": expansion_matrix(D.rev_train, seen, D.n_docs)}
        for w in W_GRID:
            for cond in ("unseen", "seen"):
                Wm = build_weights(D.fields, P["fw"], P["k1"], P["b"], exp=E[cond], exp_w=w)
                top = search(Wm, Q, k=100)
                np.save(os.path.join(save_dir, f"rot{r}_w{w}_{cond}.npy"), top.astype(np.int32))
                results[w][cond].append(recall_at_k(top, gold, ks=(10, 100)))
            print(f"rot{r} w={w}: seen {results[w]['seen'][-1]}  unseen {results[w]['unseen'][-1]}", flush=True)

    summary = []
    print(f"\n{'w':>5} | {'seen R@10':>9} {'R@100':>6} | {'unseen R@10':>11} {'R@100':>6} | {'test-like R@10':>14} {'R@100':>6}")
    for w in W_GRID:
        avg = {c: {k: float(np.mean([x[k] for x in results[w][c]])) for k in (10, 100)} for c in ("seen", "unseen")}
        tl = test_like(avg["seen"], avg["unseen"], alpha)
        summary.append({"w": w, **avg, "test_like": tl})
        print(f"{w:>5} | {avg['seen'][10]:9.4f} {avg['seen'][100]:6.4f} | {avg['unseen'][10]:11.4f} "
              f"{avg['unseen'][100]:6.4f} | {tl[10]:14.4f} {tl[100]:6.4f}")
    best = max(summary, key=lambda s: (round(s["test_like"][100], 4), s["test_like"][10]))
    print(f"\nbest w (BM25 단독, alpha={alpha:.3f}) = {best['w']}")

    # 민감도: alpha 가 범위 안 어디에 있든 최적 w 가 같은가
    sens = {}
    for a in alphas:
        b = max(summary, key=lambda s: (round(test_like(s["seen"], s["unseen"], a)[100], 4),
                                        test_like(s["seen"], s["unseen"], a)[10]))
        sens[a] = b["w"]
        tl = test_like(b["seen"], b["unseen"], a)
        print(f"  alpha={a:.3f}: best w={b['w']}  test-like R@10={tl[10]:.4f} R@100={tl[100]:.4f}")
    json.dump({"alpha": alpha, "summary": summary, "best_w_bm25_only": best["w"], "sensitivity": sens},
              open(os.path.join(OUT, "proxy_bm25.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
