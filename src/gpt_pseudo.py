"""GPT-4o mini 로 카탈로그 정보만 넣어 가상 리뷰 생성 (최종 결과에는 미사용).

호출 1,000회 상한, 모든 입력/출력은 outputs/llm/calls/ 에 저장. API 키는 OPENAI_API_KEY 환경변수.
사용법: py src/gpt_pseudo.py --dry_run | --limit 2 | --collect
"""
import argparse
import json
import os
import sys
import time

from common import OUT, SEED, load_all, split_train_val

sys.stdout.reconfigure(encoding="utf-8")
MODEL = "gpt-4o-mini"            # 규칙상 허용되는 유일한 모델
BASE_URL = None
KEY_ENV = "OPENAI_API_KEY"
MAX_CALLS = 1000
BATCH = 40
FIELD_CHARS = {"title": 200, "store": 60, "features": 400, "description": 300}
LLM_DIR = os.path.join(OUT, "llm")
CALL_DIR = os.path.join(LLM_DIR, "calls")
COUNT_PATH = os.path.join(LLM_DIR, "call_count.json")

SYSTEM = ("You write short, realistic customer reviews for online store products. "
          "You only see the product listing. Write the way real buyers talk about using the product: "
          "what they bought it for, how it worked, fit/size/quality, and small likes or complaints. "
          "Do not copy the listing text. Do not invent brand names or model numbers that are not in the listing.")

INSTRUCTION = ("For EACH product below, write ONE customer review of 30-60 words. "
               "Return only a JSON object mapping each product id to its review text, "
               'e.g. {"I00001": "...", "I00002": "..."}. Include every id exactly once.')


def targets():
    catalog, train, _ = load_all()
    _, val_idx = split_train_val(train)
    gold = {x["item_id"] for x in train}
    val_gold = {train[i]["item_id"] for i in val_idx}
    ids = [c["item_id"] for c in catalog if c["item_id"] not in gold or c["item_id"] in val_gold]
    by_id = {c["item_id"]: c for c in catalog}
    return [by_id[i] for i in ids]


def build_prompt(items):
    """카탈로그 항목만으로 프롬프트를 만든다 (리뷰 텍스트는 받지 않음)."""
    blocks = []
    for c in items:
        parts = [f"id: {c['item_id']}"]
        for f, n in FIELD_CHARS.items():
            v = " ".join(str(c.get(f) or "").split())[:n]
            if v:
                parts.append(f"{f}: {v}")
        blocks.append("\n".join(parts))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": INSTRUCTION + "\n\n" + "\n\n".join(blocks)}]


def batches():
    items = targets()
    return [items[i:i + BATCH] for i in range(0, len(items), BATCH)]


def get_count():
    return json.load(open(COUNT_PATH))["calls"] if os.path.exists(COUNT_PATH) else 0


def add_count():
    n = get_count() + 1
    json.dump({"calls": n, "max": MAX_CALLS}, open(COUNT_PATH, "w"))
    return n


def done(b):
    p = os.path.join(CALL_DIR, f"batch_{b:04d}.json")
    return os.path.exists(p) and json.load(open(p, encoding="utf-8")).get("ok")


def call(client, msgs):
    r = client.chat.completions.create(model=MODEL, messages=msgs, temperature=0.7, seed=SEED,
                                       response_format={"type": "json_object"}, max_tokens=6000)
    return r.choices[0].message.content, r.usage.model_dump() if r.usage else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="이번 실행에서 최대 호출 수")
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    os.makedirs(CALL_DIR, exist_ok=True)
    B = batches()
    n_items = sum(len(b) for b in B)

    if args.collect:
        out, missing = {}, []
        for b, items in enumerate(B):
            p = os.path.join(CALL_DIR, f"batch_{b:04d}.json")
            rec = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
            parsed = rec.get("parsed") or {}
            for c in items:
                if parsed.get(c["item_id"]):
                    out[c["item_id"]] = parsed[c["item_id"]]
                else:
                    missing.append(c["item_id"])
        json.dump(out, open(os.path.join(LLM_DIR, "pseudo_reviews.json"), "w", encoding="utf-8"), ensure_ascii=False)
        print(f"모음: {len(out)}/{n_items} 상품, 빠짐 {len(missing)}")
        return

    if args.dry_run:
        chars = [len(json.dumps(build_prompt(items), ensure_ascii=False)) for items in B]
        print(f"대상 상품 {n_items}개, 배치 {len(B)}개 (배치당 {BATCH}), 현재 누적 호출 {get_count()}/{MAX_CALLS}")
        print(f"프롬프트 길이: 평균 {sum(chars) / len(chars):.0f}자 (약 {sum(chars) / len(chars) / 4:.0f} 토큰), "
              f"전체 약 {sum(chars) / 4 / 1e6:.2f}M 입력 토큰")
        json.dump(build_prompt(B[0]), open(os.path.join(LLM_DIR, "sample_prompt.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print("예시 프롬프트: outputs/llm/sample_prompt.json")
        return

    if not os.environ.get(KEY_ENV):
        sys.exit(f"{KEY_ENV} 환경변수가 없습니다.")
    from openai import OpenAI
    client = OpenAI(api_key=os.environ[KEY_ENV], base_url=BASE_URL)
    # 모델이 없으면 다른 모델로 대체하지 않고 중단
    available = {m.id for m in client.models.list()}
    if MODEL not in available:
        sys.exit(f"게이트웨이에 {MODEL} 이 없습니다. 규칙상 다른 모델은 쓸 수 없으므로 중단합니다.")
    made = 0
    for b, items in enumerate(B):
        if done(b):
            continue
        if args.limit and made >= args.limit:
            break
        if get_count() >= MAX_CALLS:
            print(f"호출 한도 {MAX_CALLS} 도달 - 중단")
            break
        msgs = build_prompt(items)
        n = add_count()                     # 호출 전에 먼저 센다 (실패도 1회)
        made += 1
        rec = {"batch": b, "call_no": n, "model": MODEL, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "item_ids": [c["item_id"] for c in items], "input_messages": msgs}
        try:
            text, usage = call(client, msgs)
            rec.update(raw_output=text, usage=usage)
            parsed = json.loads(text)
            want = set(rec["item_ids"])
            rec["parsed"] = {k: v for k, v in parsed.items() if k in want and isinstance(v, str)}
            rec["ok"] = len(rec["parsed"]) >= 0.9 * len(want)
        except Exception as e:
            rec.update(ok=False, error=repr(e))
        json.dump(rec, open(os.path.join(CALL_DIR, f"batch_{b:04d}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"batch {b}: call {n}/{MAX_CALLS} ok={rec['ok']} parsed={len(rec.get('parsed', {}))}/{len(items)}",
              flush=True)
    print(f"이번 실행 호출 {made}회, 누적 {get_count()}/{MAX_CALLS}")


if __name__ == "__main__":
    main()
