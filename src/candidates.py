"""rrf_config.json 설정으로 proxy/테스트 후보 top-100 저장 (크로스인코더 채점 대상, ltr.py 와 같은 순서)."""
import json
import os
import sys

import numpy as np

from bm25 import Data, build_weights, expansion_matrix, query_matrix, search
from common import OUT
from proxy import load_splits, proxy_inputs

sys.stdout.reconfigure(encoding="utf-8")


def ctag(cfg):
    return "_".join(cfg["lists"]) + f"_w{cfg['bm25_w']}_" + "_".join(map(str, cfg["weights"])) + f"_k{cfg['k']}"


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


def main():
    D = Data()
    tr_idx, val_idx, splits = load_splits(D)
    cfg = json.load(open(os.path.join(OUT, "rrf_config.json")))
    P = json.load(open(os.path.join(OUT, "bm25_params.json"), encoding="utf-8"))["params"]
    bw, rw, k = cfg["bm25_w"], cfg["weights"], cfg["k"]
    load = lambda f: np.load(os.path.join(OUT, f))
    dense = [n for n in cfg["lists"] if n != "bm25"]
    print(f"lists={cfg['lists']} bm25_w={bw} weights={rw} k={k}", flush=True)

    cands, meta, qrows = [], [], []
    for r, rot in enumerate(splits):
        q_rows, _, _ = proxy_inputs(D, rot)
        dl = {n: load(f"{n}_proxy_rot{r}_top100.npy") for n in dense}
        for ci, cond in enumerate(("seen", "unseen")):
            lists = [load(os.path.join("proxy_bm25", f"rot{r}_w{bw}_{cond}.npy")) if n == "bm25" else dl[n]
                     for n in cfg["lists"]]
            cand, _ = fuse(lists, rw, k)
            cands.append(cand)
            meta.append(np.stack([np.arange(len(val_idx)), np.full(len(val_idx), r), np.full(len(val_idx), ci)], 1))
            qrows.append(np.array(q_rows))
            print(f"proxy rot{r} {cond} done", flush=True)

    q_rows = [[i * 5 + j for j in range(5)] for i in range(len(D.test))]
    Q = query_matrix(D.rev_test, q_rows)
    groups = {int(D.train_gold[i]): [i * 5 + j for j in range(5)] for i in range(len(D.train))}
    W_exp = build_weights(D.fields, P["fw"], P["k1"], P["b"],
                          exp=expansion_matrix(D.rev_train, groups, D.n_docs), exp_w=bw)
    lists = [search(W_exp, Q, k=100) if n == "bm25" else load(f"{n}_test_top100.npy") for n in cfg["lists"]]
    test_cand, _ = fuse(lists, rw, k)

    path = os.path.join(OUT, f"cands_{ctag(cfg)}.npz")
    np.savez(path, proxy_cand=np.concatenate(cands).astype(np.int32), proxy_meta=np.concatenate(meta),
             proxy_qrows=np.concatenate(qrows).astype(np.int32), test_cand=test_cand.astype(np.int32))
    print("saved", path)


if __name__ == "__main__":
    main()
