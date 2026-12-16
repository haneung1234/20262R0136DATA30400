"""bert-base-uncased 크로스인코더: (리뷰, 상품) 쌍을 리뷰별로 채점한 뒤 최대/평균/상위2 평균.

2-fold 로 학습해, 학습 상품은 그 상품을 정답으로 학습하지 않은 모델로 채점한다.
사용법:
  python src/cross_encoder.py train --fold 0|1
  python src/cross_encoder.py score --cands outputs/cands_XXX.npz
"""
import argparse
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import CACHE, OUT, SEED, clean, load_all, recall_at_k, set_seed, split_train_val

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["train", "score"])
ap.add_argument("--model", default="bert-base-uncased")
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--cands", default=None)
ap.add_argument("--neg", default="bm25,bert")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--reviews_per_query", type=int, default=2)
ap.add_argument("--group", type=int, default=8, help="정답 1 + 오답 (group-1)")
ap.add_argument("--batch", type=int, default=16, help="스텝당 그룹 수")
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--r_len", type=int, default=96, help="리뷰 최대 토큰")
ap.add_argument("--d_len", type=int, default=128, help="상품 텍스트 최대 토큰")
ap.add_argument("--score_batch", type=int, default=1024)
ap.add_argument("--shard", type=int, default=1000, help="채점 저장 단위 (쿼리 수)")
ap.add_argument("--limit_queries", type=int, default=0, help="스모크 테스트용 쿼리 수 제한")
ap.add_argument("--device", default="cuda")
args = ap.parse_args()

# 사전학습 리랭커는 사용하지 않음 (학습 데이터 확인 불가)
BANNED = ("e5-base-v2", "e5-large-v2", "bge", "qwen", "gte-", "minilm", "mpnet", "ms-marco", "cross-encoder/",
          "reranker", "modernbert")
if any(b in args.model.lower() for b in BANNED):
    raise SystemExit(f"사용 금지 모델: {args.model}")

set_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
dev = args.device
if dev == "cuda":
    major, _ = torch.cuda.get_device_capability()
    amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    print(f"GPU={torch.cuda.get_device_name()} amp={amp_dtype}", flush=True)
else:
    amp_dtype = torch.bfloat16
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
SMOKE = "_smoke" if args.limit_queries else ""

catalog, train, test = load_all()
item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
gold = np.array([item_index[x["item_id"]] for x in train])
tr_idx, val_idx = split_train_val(train)
n_docs = len(catalog)

# 2-fold: 학습 상품은 그 상품을 정답으로 학습하지 않은 모델로 채점
_perm = list(tr_idx)
random.Random(SEED).shuffle(_perm)
QFOLD = {i: k % 2 for k, i in enumerate(_perm)}
ITEM_MODEL = np.arange(n_docs) % 2
for i, f in QFOLD.items():
    ITEM_MODEL[gold[i]] = 1 - f

tok = AutoTokenizer.from_pretrained(args.model)
CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
USE_TT = "token_type_ids" in tok.model_input_names


def doc_text(c):
    parts = [c.get(f) or "" for f in ("title", "store", "features", "description")]
    return ". ".join(" ".join(clean(p).split()) for p in parts if p and p.strip())


def tokenize_all():
    enc = lambda texts, n: tok(texts, add_special_tokens=False, truncation=True, max_length=n)["input_ids"]
    return {"doc": enc([doc_text(c) for c in catalog], args.d_len),
            "train": enc([" ".join(clean(r["text"]).split()) for x in train for r in x["reviews"]], args.r_len),
            "test": enc([" ".join(clean(r["text"]).split()) for x in test for r in x["reviews"]], args.r_len)}


tpath = os.path.join(CACHE, f"ce_tok_{args.model.replace('/', '_')}_{args.r_len}_{args.d_len}.pkl")
if os.path.exists(tpath):
    TOK = pickle.load(open(tpath, "rb"))
else:
    TOK = tokenize_all()
    pickle.dump(TOK, open(tpath, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
DLEN = np.array([len(x) for x in TOK["doc"]])
log("토큰화 완료")


def make_batch(pairs):
    L = max(len(r) + len(d) + 3 for r, d in pairs)
    ids = np.full((len(pairs), L), PAD, np.int64)
    tt = np.zeros((len(pairs), L), np.int64)
    am = np.zeros((len(pairs), L), np.int64)
    for i, (r, d) in enumerate(pairs):
        seq = [CLS] + r + [SEP] + d + [SEP]
        ids[i, :len(seq)] = seq
        tt[i, len(r) + 2:len(seq)] = 1
        am[i, :len(seq)] = 1
    b = {"input_ids": torch.from_numpy(ids).to(dev), "attention_mask": torch.from_numpy(am).to(dev)}
    if USE_TT:
        b["token_type_ids"] = torch.from_numpy(tt).to(dev)
    return b


def model_dir(f):
    return os.path.join(OUT, f"ce_model_fold{f}{SMOKE}")


def train_fold(f):
    out_dir = model_dir(f)
    if os.path.exists(os.path.join(out_dir, "done.json")):
        log(f"fold {f} 이미 학습됨 - 건너뜀")
        return
    pools = [np.load(os.path.join(OUT, f"{n}_train_top50.npy")) for n in args.neg.split(",")]
    queries = [i for i in tr_idx if QFOLD[i] == f]
    if args.limit_queries:
        queries = queries[:args.limit_queries]
    row_of = {i: r for r, i in enumerate(tr_idx)}
    rng = random.Random(SEED + f)
    groups = []
    for _ in range(args.epochs):
        for i in queries:
            pool = sorted({int(x) for pl in pools for x in pl[row_of[i]][:30]} - {int(gold[i])})
            for j in rng.sample(range(5), args.reviews_per_query):
                negs = rng.sample(pool, args.group - 2)
                rnd = rng.randrange(n_docs)
                while rnd == gold[i] or rnd in negs:
                    rnd = rng.randrange(n_docs)
                groups.append((i * 5 + j, [int(gold[i])] + negs + [rnd]))
    rng.shuffle(groups)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_steps = (len(groups) + args.batch - 1) // args.batch
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * n_steps), n_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda" and amp_dtype == torch.float16))
    model.train()
    log(f"fold {f}: 쿼리 {len(queries)}, 그룹 {len(groups)}, 스텝 {n_steps}")
    run = 0.0
    for s in range(n_steps):
        gb = groups[s * args.batch:(s + 1) * args.batch]
        pairs = [(TOK["train"][r], TOK["doc"][d]) for r, ds in gb for d in ds]
        with torch.autocast(dev, dtype=amp_dtype):
            logits = model(**make_batch(pairs)).logits.float().view(len(gb), -1)
        loss = F.cross_entropy(logits, torch.zeros(len(gb), dtype=torch.long, device=dev))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
        if s % 100 == 0 or s == n_steps - 1:
            el = time.time() - T0
            log(f"fold {f} step {s}/{n_steps} loss {run:.4f} (eta {el / (s + 1) * (n_steps - s - 1) / 60:.0f}m)")
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    json.dump({"fold": f, "queries": len(queries), "groups": len(groups), "steps": n_steps, "args": vars(args),
               "final_loss": run}, open(os.path.join(out_dir, "done.json"), "w"), indent=1)
    log(f"fold {f} 저장: {out_dir}")
    sanity_check(model, n=20 if SMOKE else 200)


@torch.no_grad()
def sanity_check(model, n=200):
    """검증 쿼리 일부에서 BM25 top-50 을 이 모델로만 재정렬해 R@10 비교 (검증 정답은 어느 fold 도 학습 안 함)."""
    bm = np.load(os.path.join(OUT, "bm25_val_top100.npy"))[:n, :50]
    g = gold[val_idx[:n]]
    model.eval()
    S = np.zeros(bm.shape, np.float32)
    for q in range(n):
        i = val_idx[q]
        pairs = [(TOK["train"][i * 5 + j], TOK["doc"][d]) for j in range(5) for d in bm[q]]
        with torch.autocast(dev, dtype=amp_dtype):
            sc = model(**make_batch(pairs)).logits.float().view(5, -1).cpu().numpy()
        S[q] = sc.mean(0)
    top = np.take_along_axis(bm, np.argsort(-S, 1, kind="stable"), 1)
    log(f"sanity (검증 {n}개, BM25 top-50 재정렬): BM25 R@10={recall_at_k(bm, g, ks=(10,))[10]:.3f} -> "
        f"CE R@10={recall_at_k(top, g, ks=(10,))[10]:.3f}")
    model.train()


def agg(sc):
    """sc: (리뷰 수, 상품 수) -> (상품 수, 3) = 최대 / 평균 / 상위 2개 평균."""
    srt = -np.sort(-sc, axis=0)
    return np.stack([srt[0], sc.mean(0), srt[:2].mean(0)], axis=1)


@torch.no_grad()
def score_pairs(models, R, pr, pd):
    pm = ITEM_MODEL[pd]
    out = np.empty(len(pr), np.float32)
    lens = np.array([len(R[a]) for a in pr]) + DLEN[pd]
    for m, model in enumerate(models):
        idx = np.where(pm == m)[0]
        idx = idx[np.argsort(lens[idx], kind="stable")]
        for s in range(0, len(idx), args.score_batch):
            b = idx[s:s + args.score_batch]
            with torch.autocast(dev, dtype=amp_dtype):
                lg = model(**make_batch([(R[pr[k]], TOK["doc"][pd[k]]) for k in b])).logits
            out[b] = lg.float().view(-1).cpu().numpy()
    return out


def score_set(name, models, R, qrows, items, shard_dir):
    """qrows[q]: 쿼리 q 의 리뷰 행 번호들 (R 의 인덱스), items[q]: 채점할 상품 배열. -> 쿼리별 (상품 수, 3)."""
    res = []
    nq = len(qrows)
    for s in range(0, nq, args.shard):
        p = os.path.join(shard_dir, f"{name}_{s:06d}.pkl")
        if os.path.exists(p):
            res.extend(pickle.load(open(p, "rb")))
            continue
        qs = range(s, min(s + args.shard, nq))
        pr, pd, own = [], [], []
        for q in qs:
            for a in qrows[q]:
                pr.extend([a] * len(items[q]))
                pd.extend(items[q].tolist())
        sc = score_pairs(models, R, np.array(pr), np.array(pd))
        part, o = [], 0
        for q in qs:
            n = len(qrows[q]) * len(items[q])
            part.append(agg(sc[o:o + n].reshape(len(qrows[q]), len(items[q]))).astype(np.float32))
            o += n
        pickle.dump(part, open(p, "wb"))
        res.extend(part)
        log(f"{name}: {min(s + args.shard, nq)}/{nq} 쿼리 채점")
    return res


def score():
    z = np.load(args.cands)
    tag = os.path.basename(args.cands)[len("cands_"):-len(".npz")]
    shard_dir = os.path.join(OUT, f"ce_parts_{tag}{SMOKE}")
    os.makedirs(shard_dir, exist_ok=True)
    models = []
    for f in (0, 1):
        m = AutoModelForSequenceClassification.from_pretrained(model_dir(f)).to(dev).eval()
        models.append(m)
    pc, pm, pq, tc = z["proxy_cand"], z["proxy_meta"], z["proxy_qrows"], z["test_cand"]
    lim = args.limit_queries or None

    # seen/unseen 후보 합집합을 한 번만 채점
    keys = sorted({(int(r), int(q)) for q, r, _ in pm})[:lim]
    rows_of = {}
    for n, (q, r, c) in enumerate(pm):
        rows_of.setdefault((int(r), int(q)), []).append(n)
    uni = [np.unique(pc[rows_of[k]]) for k in keys]
    qr = [pq[rows_of[k][0]].tolist() for k in keys]
    sc = score_set("proxy", models, TOK["train"], qr, uni, shard_dir)
    P = np.full(pc.shape + (3,), np.nan, np.float32)
    for k, u, s in zip(keys, uni, sc):
        for n in rows_of[k]:
            P[n] = s[np.searchsorted(u, pc[n])]

    nt = len(tc) if lim is None else min(lim, len(tc))
    tq = [[i * 5 + j for j in range(5)] for i in range(nt)]
    sc = score_set("test", models, TOK["test"], tq, [tc[i] for i in range(nt)], shard_dir)
    Tt = np.full(tc.shape + (3,), np.nan, np.float32)
    Tt[:nt] = np.stack(sc)

    path = os.path.join(OUT, f"ce_scores_{tag}{SMOKE}.npz")
    np.savez(path, proxy=P, test=Tt, proxy_cand=pc, test_cand=tc)
    # 참고: CE 점수 단독 R@10
    val_gold = gold[val_idx]
    for c, cond in enumerate(("seen", "unseen")):
        rows = np.where((pm[:, 2] == c) & ~np.isnan(P[:, 0, 1]))[0]
        if len(rows):
            top = np.take_along_axis(pc[rows], np.argsort(-P[rows, :, 1], 1, kind="stable"), 1)
            log(f"proxy {cond}: CE 평균 점수 단독 R@10={recall_at_k(top, val_gold[pm[rows, 0]], ks=(10,))[10]:.4f} "
                f"(RRF 순서 {recall_at_k(pc[rows], val_gold[pm[rows, 0]], ks=(10,))[10]:.4f})")
    log(f"saved {path}")


if args.cmd == "train":
    train_fold(args.fold)
else:
    score()
