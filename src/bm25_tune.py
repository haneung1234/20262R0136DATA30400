"""BM25 파라미터(k1, b, 필드 가중치) 좌표 탐색. 기준: R@100, 동점이면 R@10."""
import json
import os
import time

from bm25 import Data, build_weights, query_matrix, search
from common import OUT, fmt, recall_at_k, set_seed, split_train_val

set_seed()
t0 = time.time()
D = Data()
print(f"data ready {time.time() - t0:.0f}s, vocab={len(D.vocab)}")

_, val_idx = split_train_val(D.train)
Qv = query_matrix(D.rev_train, [[i * 5 + j for j in range(5)] for i in val_idx])
gold = D.train_gold[val_idx]


def evaluate(p):
    W = build_weights(D.fields, p["fw"], p["k1"], p["b"])
    return recall_at_k(search(W, Qv, k=100), gold, ks=(10, 100))


def key(r):
    return (round(r[100], 4), r[10])


GRID = {
    "k1": [0.9, 1.2, 2.0, 3.0, 4.0, 6.0],
    "b": [0.5, 0.75, 0.9, 1.0],
    "title": [1, 2, 3, 4, 6],
    "store": [0, 1, 2, 3, 4],
    "features": [0.25, 0.5, 1, 2],
    "description": [0.25, 0.5, 1],
}

p = {"k1": 1.2, "b": 0.75, "fw": {"title": 1, "store": 1, "features": 1, "description": 1}}
t = time.time()
best = evaluate(p)
print(f"start {fmt(best)}  ({time.time() - t:.0f}s/eval)")
log = []
for rnd in range(2):
    for name, values in GRID.items():
        for v in values:
            q = {"k1": p["k1"], "b": p["b"], "fw": dict(p["fw"])}
            if name in ("k1", "b"):
                if q[name] == v:
                    continue
                q[name] = v
            else:
                if q["fw"][name] == v:
                    continue
                q["fw"][name] = v
            r = evaluate(q)
            log.append({"params": q, "recall": r})
            mark = ""
            if key(r) > key(best):
                best, p, mark = r, q, "  <- best"
            print(f"r{rnd} {name}={v}: {fmt(r)}{mark}", flush=True)
    print(f"round {rnd} best: {p} {fmt(best)}")

with open(os.path.join(OUT, "bm25_params.json"), "w", encoding="utf-8") as f:
    json.dump({"params": p, "val_recall": best, "log": log}, f, indent=1)
print("saved outputs/bm25_params.json", f"total {time.time() - t0:.0f}s")
