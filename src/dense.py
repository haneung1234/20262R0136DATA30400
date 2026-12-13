"""Dense bi-encoder 학습과 후보 생성 (InfoNCE + 하드 네거티브, 쿼리 = 리뷰 임베딩 평균).

예: python src/dense.py --name e5 --model intfloat/e5-base --prefix e5 --neg bm25,bert
"""
import argparse
import json
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # 메모리 단편화 완화

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common import OUT, SEED, clean, load_all, recall_at_k, set_seed, split_train_val

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", default="none", choices=["none", "e5"])
ap.add_argument("--neg", default="bm25", help="하드 네거티브 풀: outputs/{x}_train_top50.npy, 쉼표 구분")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--hard", type=int, default=3)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--q_len", type=int, default=128)
ap.add_argument("--d_len", type=int, default=256)
ap.add_argument("--min_reviews", type=int, default=3, help="review dropout 최소 리뷰 수 (5면 끔)")
ap.add_argument("--no_grad_ckpt", action="store_true", help="gradient checkpointing 끄기 (기본은 켬, T4 메모리용)")
ap.add_argument("--enc_batch", type=int, default=256)
ap.add_argument("--device", default="cuda")
ap.add_argument("--no_epoch_eval", action="store_true",
                help="학습 전/epoch 별 검증 평가 생략 (시간 절약, 마지막 가중치 사용). 1 epoch 학습 시 권장")
ap.add_argument("--max_steps", type=int, default=0, help="epoch 당 step 상한 (스모크 테스트용, 0=전체)")
args = ap.parse_args()

set_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# 학습 데이터가 공개되지 않은 모델은 사용 금지 (e5 는 v1 만)
BANNED = ("e5-base-v2", "e5-large-v2", "e5-small-v2", "bge-", "qwen", "gte-", "minilm", "mpnet")
if any(b in args.model.lower() for b in BANNED):
    raise SystemExit(f"사용 금지 모델: {args.model} (학습 데이터 확인 불가). e5 는 v1(intfloat/e5-base 등)만 사용.")

dev = args.device
if dev == "cuda":
    # T4 는 bf16 하드웨어 지원이 없어 fp16 사용
    major, _ = torch.cuda.get_device_capability()
    amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    print(f"GPU={torch.cuda.get_device_name()}  amp={amp_dtype}", flush=True)
else:
    amp_dtype = torch.bfloat16
print(f"args={vars(args)}", flush=True)

catalog, train, test = load_all()
item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
gold = np.array([item_index[x["item_id"]] for x in train])
tr_idx, val_idx = split_train_val(train)
QP, DP = ("query: ", "passage: ") if args.prefix == "e5" else ("", "")


def doc_text(c):
    parts = [c.get(f) or "" for f in ("title", "store", "features", "description")]
    return DP + ". ".join(clean(p).strip() for p in parts if p and p.strip())


docs = [doc_text(c) for c in catalog]
rev_train = [[QP + clean(r["text"]).strip() for r in x["reviews"]] for x in train]
rev_test = [[QP + clean(r["text"]).strip() for r in x["reviews"]] for x in test]

pools = [np.load(os.path.join(OUT, f"{n}_train_top50.npy")) for n in args.neg.split(",")]
neg_pool = []
for row, i in enumerate(tr_idx):
    p = set()
    for pl in pools:
        p.update(int(x) for x in pl[row])
    p.discard(int(gold[i]))
    neg_pool.append(sorted(p))

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model).to(dev)
if not args.no_grad_ckpt:
    model.gradient_checkpointing_enable()


def embed(texts, max_len):
    b = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
    with torch.autocast(dev, dtype=amp_dtype):
        h = model(**b).last_hidden_state
    h = h.float()
    m = b["attention_mask"].unsqueeze(-1).float()
    e = (h * m).sum(1) / m.sum(1).clamp(min=1)          # mean pooling
    return F.normalize(e, dim=-1)


@torch.no_grad()
def encode(texts, max_len):
    model.eval()
    order = np.argsort([-len(t) for t in texts])        # 길이순 정렬로 패딩 절약
    out = torch.empty(len(texts), model.config.hidden_size, dtype=torch.float16)
    for s in range(0, len(texts), args.enc_batch):
        idx = order[s:s + args.enc_batch]
        out[torch.as_tensor(idx)] = embed([texts[i] for i in idx], max_len).half().cpu()
    return out


def query_vecs(rev_emb, groups):
    """rev_emb: (n_inst*5, d), groups: 인스턴스별 리뷰 번호 리스트 -> 평균 후 정규화."""
    return torch.stack([F.normalize(rev_emb[g].float().mean(0), dim=-1) for g in groups])


@torch.no_grad()
def retrieve(qv, dv, k):
    dv = dv.to(dev) if dev == "cuda" else dv.float()
    tops, scs = [], []
    for s in range(0, len(qv), 1024):
        S = qv[s:s + 1024].to(dev).to(dv.dtype) @ dv.T
        v, i = torch.topk(S.float(), k, dim=1)
        tops.append(i.cpu().numpy())
        scs.append(v.cpu().numpy())
    return np.vstack(tops), np.vstack(scs)


def eval_val():
    dv = encode(docs, args.d_len)
    re = encode([r for i in val_idx for r in rev_train[i]], args.q_len)
    qv = query_vecs(re, [list(range(j * 5, j * 5 + 5)) for j in range(len(val_idx))])
    top, _ = retrieve(qv, dv, 100)
    return recall_at_k(top, gold[val_idx], ks=(1, 10, 100))


steps_per_epoch = len(tr_idx) // args.batch
if args.max_steps:
    steps_per_epoch = min(steps_per_epoch, args.max_steps)
total = steps_per_epoch * args.epochs
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda" and amp_dtype == torch.float16)
rng = random.Random(SEED)
log = {"args": vars(args), "epochs": []}

best_r, best_state = -1.0, None
if not args.no_epoch_eval:
    r0 = eval_val()
    print("epoch 0 (pretrained)", r0, flush=True)
    log["epochs"].append({"epoch": 0, "val": r0})
    best_r = r0[10]

for ep in range(1, args.epochs + 1):
    model.train()
    order = list(range(len(tr_idx)))
    rng.shuffle(order)
    t0, run = time.time(), 0.0
    for step in range(steps_per_epoch):
        rows = order[step * args.batch:(step + 1) * args.batch]
        inst = [tr_idx[r] for r in rows]
        # 쿼리: 리뷰 3~5개 무작위
        texts, owner = [], []
        for qi, i in enumerate(inst):
            n = rng.randint(args.min_reviews, 5)
            for j in sorted(rng.sample(range(5), n)):
                texts.append(rev_train[i][j])
                owner.append(qi)
        # 문서: 정답 + 하드 네거티브
        d_items = []
        for r, i in zip(rows, inst):
            d_items.append(int(gold[i]))
            d_items.extend(rng.sample(neg_pool[r], args.hard))
        q_gold = torch.tensor([int(gold[i]) for i in inst], device=dev)
        d_ids = torch.tensor(d_items, device=dev)

        re = embed(texts, args.q_len)
        own = torch.tensor(owner, device=dev)
        q = torch.zeros(len(inst), re.shape[1], device=dev).index_add_(0, own, re)
        q = F.normalize(q, dim=-1)
        d = embed([docs[x] for x in d_items], args.d_len)

        logits = q @ d.T / args.tau
        pos_col = torch.arange(len(inst), device=dev) * (1 + args.hard)
        same = d_ids.unsqueeze(0) == q_gold.unsqueeze(1)            # 같은 상품 칸
        same[torch.arange(len(inst)), pos_col] = False               # 자기 정답 칸은 남김
        logits = logits.masked_fill(same, float("-inf"))
        loss = F.cross_entropy(logits, pos_col)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run += loss.item()
        if (step + 1) % 100 == 0:
            el = time.time() - t0
            print(f"ep{ep} step {step + 1}/{steps_per_epoch} loss {run / 100:.4f} "
                  f"({el / (step + 1):.2f}s/step, eta {el / (step + 1) * (steps_per_epoch - step - 1) / 60:.0f}m)",
                  flush=True)
            run = 0.0
    if args.no_epoch_eval:
        print(f"epoch {ep} done", flush=True)
        continue
    r = eval_val()
    print(f"epoch {ep} val {r}", flush=True)
    log["epochs"].append({"epoch": ep, "val": r})
    if r[10] > best_r:
        best_r = r[10]
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

if best_state is not None:
    model.load_state_dict(best_state)
if not args.no_epoch_eval:
    print(f"best val R@10 = {best_r:.4f}", flush=True)

dv = encode(docs, args.d_len)
re_tr = encode([r for rs in rev_train for r in rs], args.q_len)
re_te = encode([r for rs in rev_test for r in rs], args.q_len)
five = lambda idx: [list(range(i * 5, i * 5 + 5)) for i in idx]

top, _ = retrieve(query_vecs(re_tr, five(val_idx)), dv, 100)
log["final_val"] = recall_at_k(top, gold[val_idx])
print("final val", log["final_val"], flush=True)
np.save(os.path.join(OUT, f"{args.name}_val_top100.npy"), top.astype(np.int32))

top, _ = retrieve(query_vecs(re_tr, five(tr_idx)), dv, 50)
np.save(os.path.join(OUT, f"{args.name}_train_top50.npy"), top.astype(np.int32))

top, sc = retrieve(query_vecs(re_te, five(range(len(test)))), dv, 100)
np.save(os.path.join(OUT, f"{args.name}_test_top100.npy"), top.astype(np.int32))
np.save(os.path.join(OUT, f"{args.name}_test_scores100.npy"), sc.astype(np.float32))

splits = json.load(open(os.path.join(OUT, "proxy_splits.json")))
for r, rot in enumerate(splits):
    held = {int(i): js for i, js in rot["val_held"].items()}
    groups = [[i * 5 + j for j in range(5) if j not in held[i]] for i in sorted(held)]
    top, _ = retrieve(query_vecs(re_tr, groups), dv, 100)
    np.save(os.path.join(OUT, f"{args.name}_proxy_rot{r}_top100.npy"), top.astype(np.int32))
    print(f"proxy rot{r} (3 reviews)", recall_at_k(top, gold[sorted(held)], ks=(10, 100)), flush=True)

json.dump(log, open(os.path.join(OUT, f"{args.name}_log.json"), "w"), indent=1)
print("done", flush=True)
