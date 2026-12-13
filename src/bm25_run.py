"""BM25 후보(검증, 학습부 top-50, 테스트)와 제출 파일 생성.

사용법: py src/bm25_run.py [w]
"""
import csv
import json
import os
import sys

import numpy as np

from bm25 import Data, build_weights, expansion_matrix, query_matrix, search
from common import OUT, fmt, recall_at_k, set_seed, split_train_val

set_seed()
D = Data()
P = json.load(open(os.path.join(OUT, "bm25_params.json"), encoding="utf-8"))["params"]
if len(sys.argv) > 1:
    w = float(sys.argv[1])
else:
    w = json.load(open(os.path.join(OUT, "proxy_bm25.json")))["best_w_bm25_only"]
print(f"params={P}  expansion w={w}")

tr_idx, val_idx = split_train_val(D.train)
W0 = build_weights(D.fields, P["fw"], P["k1"], P["b"])

# 검증 (확장 없음)
Qv = query_matrix(D.rev_train, [[i * 5 + j for j in range(5)] for i in val_idx])
tv = search(W0, Qv, k=100)
print("val", fmt(recall_at_k(tv, D.train_gold[val_idx])))
np.save(os.path.join(OUT, "bm25_val_top100.npy"), tv.astype(np.int32))

# 학습부 top-50 (하드 네거티브 풀)
Qtr = query_matrix(D.rev_train, [[i * 5 + j for j in range(5)] for i in tr_idx])
ttr = search(W0, Qtr, k=50)
print("train-part", fmt(recall_at_k(ttr, D.train_gold[tr_idx], ks=(1, 10, 50))))
np.save(os.path.join(OUT, "bm25_train_top50.npy"), ttr.astype(np.int32))

# 테스트
Qt = query_matrix(D.rev_test, [[i * 5 + j for j in range(5)] for i in range(len(D.test))])
tt0 = search(W0, Qt, k=100)
np.save(os.path.join(OUT, "bm25_test_noexp_top100.npy"), tt0.astype(np.int32))
E = expansion_matrix(D.rev_train, {int(D.train_gold[i]): [i * 5 + j for j in range(5)]
                                   for i in range(len(D.train))}, D.n_docs)
tt = search(build_weights(D.fields, P["fw"], P["k1"], P["b"], exp=E, exp_w=w), Qt, k=100)
np.save(os.path.join(OUT, "bm25_test_top100.npy"), tt.astype(np.int32))
seen = np.isin(tt[:, 0], D.train_gold).mean()
seen0 = np.isin(tt0[:, 0], D.train_gold).mean()
print(f"test top-1 이 학습 상품인 비율: 확장 없음 {seen0:.3f} -> 확장 {seen:.3f}")

path = os.path.join(OUT, "submission_bm25.csv")
with open(path, "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
    for x, row in zip(D.test, tt[:, :10]):
        wr.writerow([x["query_id"]] + [D.item_ids[j] for j in row])
print("saved", path)
