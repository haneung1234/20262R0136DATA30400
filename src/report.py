"""보고서용 자료: 단일 방법 제출 파일, 검색기별 검증 성능 표, 성공/실패 사례.

사용법: py src/report.py --oof outputs/ltr_oof_v6_a0.5.npz
"""
import argparse
import ast
import csv
import json
import os

import numpy as np

from common import OUT, load_all, recall_at_k, split_train_val

ap = argparse.ArgumentParser()
ap.add_argument("--oof", default=os.path.join(OUT, "ltr_oof_v6_a0.5.npz"))
ap.add_argument("--n_cases", type=int, default=4)
args = ap.parse_args()

catalog, train, test = load_all()
item_ids = [c["item_id"] for c in catalog]
idx_of = {x: i for i, x in enumerate(item_ids)}
train_gold = np.array([idx_of[x["item_id"]] for x in train])
tr_idx, val_idx = split_train_val(train)
gold = train_gold[val_idx]
RDIR = os.path.join(OUT, "report")
os.makedirs(RDIR, exist_ok=True)


def write_sub(name, top):
    path = os.path.join(RDIR, f"submission_{name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for x, row in zip(test, top[:, :10]):
            wr.writerow([x["query_id"]] + [item_ids[j] for j in row])
    print("saved", path)


# 1) 단일 방법 제출 파일 + 검증(리뷰 5개) 성능
cfg = json.load(open(os.path.join(OUT, "rrf_config.json")))
ctag = "_".join(cfg["lists"]) + f"_w{cfg['bm25_w']}_" + "_".join(map(str, cfg["weights"])) + f"_k{cfg['k']}"
rows = []
for n, label in [("bm25", "BM25 (필드 가중)"), ("bert", "BERT-base bi-encoder"), ("e5", "e5-base v1"),
                 ("e5l", "e5-large v1"), ("ctr", "Contriever-msmarco")]:
    v = np.load(os.path.join(OUT, f"{n}_val_top100.npy"))
    r = recall_at_k(v, gold)
    rows.append({"method": label, "val_R@10": r[10], "val_R@100": r[100]})
    if n != "bm25":
        write_sub(f"dense_{n}", np.load(os.path.join(OUT, f"{n}_test_top100.npy")))
c = np.load(os.path.join(OUT, f"cands_{ctag}.npz"))
write_sub("rrf5", c["test_cand"])
json.dump(rows, open(os.path.join(RDIR, "retrievers_val.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for r in rows:
    print(f"{r['method']:<24} val R@10={r['val_R@10']:.4f}  R@100={r['val_R@100']:.4f}")

# 2) 사례: proxy 회전 0 (리뷰 3개 쿼리), seen/unseen 두 조건
z = np.load(args.oof)
oof, cand, meta = z["oof"], z["cand"], z["meta"]
splits = [{k: {int(i): v for i, v in d.items()} for k, d in x.items()}
          for x in json.load(open(os.path.join(OUT, "proxy_splits.json")))]


def reviews(i):
    rs = train[i]["reviews"]
    return ast.literal_eval(rs) if isinstance(rs, str) else rs


CAT = {int(d): train[i]["category_path"] for i, d in enumerate(train_gold)}


def item(d):
    x = catalog[d]
    cat = CAT.get(d, "")
    return {"item_id": x["item_id"], "title": x.get("title"), "store": x.get("store"),
            "features": (x.get("features") or "")[:300], "category": cat}


cases = {"success": [], "failure": []}
rng = np.random.RandomState(0)
for ci, cond in enumerate(("seen", "unseen")):
    held = splits[0]["val_held"]
    blk = np.where((meta[:, 1] == 0) & (meta[:, 2] == ci))[0]
    for kind in ("success", "failure"):
        pool = []
        for g in blk:
            qp = meta[g, 0]
            order = np.argsort(-oof[g], kind="stable")
            pos_ltr = np.where(cand[g][order] == gold[qp])[0]
            pos_rrf = np.where(cand[g] == gold[qp])[0]
            if kind == "success" and len(pos_ltr) and pos_ltr[0] == 0 and len(pos_rrf) and pos_rrf[0] >= 10:
                pool.append((g, qp, order, int(pos_rrf[0]), 0))
            if kind == "failure" and len(pos_ltr) and pos_ltr[0] >= 10:
                pool.append((g, qp, order, int(pos_rrf[0]), int(pos_ltr[0])))
        for g, qp, order, prr, plt in [pool[i] for i in rng.permutation(len(pool))[:args.n_cases]]:
            i = val_idx[qp]
            hj = set(held[i])
            rv = reviews(i)
            cases[kind].append({
                "condition": cond, "query_id": train[i]["query_id"],
                "query_reviews": [{"rating": r.get("rating"), "text": r["text"][:400]}
                                  for j, r in enumerate(rv) if j not in hj],
                "gold": item(int(gold[qp])), "gold_rank_rrf": prr + 1, "gold_rank_ltr": plt + 1,
                "ltr_top3": [item(int(d)) for d in cand[g][order][:3]]})
        print(f"{cond} {kind}: 후보 {len(pool)}개 중 {min(len(pool), args.n_cases)}개 저장")
json.dump(cases, open(os.path.join(RDIR, "cases.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", os.path.join(RDIR, "cases.json"))
