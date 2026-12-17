"""공통 유틸: 시드 고정, 데이터 로드, 검증 분리, 텍스트 정제/토큰화, Recall@K."""
import json
import os
import pickle
import random
import re
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, os.environ.get("OUT_DIR", "outputs"))   # 다른 폴더에 결과를 쓰려면 OUT_DIR 지정
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)

SEED = 42
N_VAL = 2000


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_json(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return json.load(f)


def load_all():
    catalog = load_json("catalog.json")
    train = load_json("train_gold.json")
    test = load_json("test_queries.json")
    return catalog, train, test


def split_train_val(train, n_val=N_VAL, seed=SEED):
    """학습 인스턴스를 (학습부, 검증부) 인덱스로 나눈다. 시드 고정으로 항상 같은 분할."""
    idx = list(range(len(train)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    val_idx = sorted(idx[:n_val])
    tr_idx = sorted(idx[n_val:])
    return tr_idx, val_idx


_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_TAG = re.compile(r"<[^>]+>")
_WORD = re.compile(r"[a-z0-9]+")


def clean(text):
    if not text:
        return ""
    text = _VIDEO.sub(" ", text)
    text = _TAG.sub(" ", text)
    return text


def _stopwords():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return frozenset(ENGLISH_STOP_WORDS)


_STOP = _stopwords()
_stemmer = None


@lru_cache(maxsize=None)
def _stem(word):
    global _stemmer
    if _stemmer is None:
        from nltk.stem import PorterStemmer
        _stemmer = PorterStemmer()
    return _stemmer.stem(word)


def tokenize(text):
    """소문자 -> 영숫자 단어 분리 -> 불용어 제거 -> Porter 어간 추출."""
    words = _WORD.findall(clean(text).lower())
    return [_stem(w) for w in words if w not in _STOP and len(w) > 1]


def cached(name, fn):
    """fn() 결과를 outputs/cache/name.pkl 에 저장해 두고 재사용."""
    path = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    obj = fn()
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return obj


def recall_at_k(topk, gold, ks=(1, 10, 50, 100)):
    """topk: (nq, K) 상품 인덱스, gold: (nq,) 정답 인덱스."""
    topk = np.asarray(topk)
    gold = np.asarray(gold)[:, None]
    hit = topk == gold
    return {k: float(hit[:, :k].any(axis=1).mean()) for k in ks if k <= topk.shape[1]}


def fmt(rec):
    return "  ".join(f"R@{k}={v:.4f}" for k, v in rec.items())
