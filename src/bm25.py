"""필드 가중 BM25 (+ 학습 리뷰로 상품 문서 확장, 확장 필드는 리뷰당 평균 tf 로 정규화)."""
import numpy as np
import scipy.sparse as sp

from common import cached, load_all, tokenize

FIELDS = ("title", "store", "features", "description")


def _tok_catalog(catalog):
    return {f: [tokenize(c.get(f) or "") for c in catalog] for f in FIELDS}


def _tok_reviews(instances):
    # 인스턴스 i 의 j번째 리뷰 -> 행 i*5+j
    return [tokenize(r["text"]) for x in instances for r in x["reviews"]]


def build_vocab(*token_lists):
    vocab = {}
    for tl in token_lists:
        for toks in tl:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
    return vocab


def count_matrix(token_lists, vocab):
    indptr = [0]
    indices = []
    for toks in token_lists:
        ids = [vocab[t] for t in toks if t in vocab]
        indices.extend(ids)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    m = sp.csr_matrix((data, np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int64)),
                      shape=(len(token_lists), len(vocab)))
    m.sum_duplicates()
    return m


class Data:
    """카탈로그 필드 행렬, 리뷰 행렬, 인덱스 매핑을 한 번만 만들어 캐시."""

    def __init__(self):
        catalog, train, test = load_all()
        self.catalog, self.train, self.test = catalog, train, test
        self.item_index = {c["item_id"]: i for i, c in enumerate(catalog)}
        self.item_ids = [c["item_id"] for c in catalog]
        self.train_gold = np.array([self.item_index[x["item_id"]] for x in train])

        def build():
            tc = _tok_catalog(catalog)
            tr = _tok_reviews(train)
            te = _tok_reviews(test)
            vocab = build_vocab(*tc.values(), tr, te)
            fields = {f: count_matrix(tc[f], vocab) for f in FIELDS}
            return dict(vocab=vocab, fields=fields,
                        rev_train=count_matrix(tr, vocab), rev_test=count_matrix(te, vocab))

        m = cached("bm25_matrices", build)
        self.vocab = m["vocab"]
        self.fields = m["fields"]
        self.rev_train = m["rev_train"]
        self.rev_test = m["rev_test"]
        self.n_docs = len(catalog)


def select_rows(groups, n_cols, normalize=False):
    """groups[i] = 합칠 행 번호 리스트 -> (len(groups), n_cols) 선택 행렬.
    normalize=True 면 각 행을 리뷰 수로 나눠 평균을 만든다."""
    rows, cols, vals = [], [], []
    for i, g in enumerate(groups):
        if not g:
            continue
        v = 1.0 / len(g) if normalize else 1.0
        rows.extend([i] * len(g))
        cols.extend(g)
        vals.extend([v] * len(g))
    return sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)),
                         shape=(len(groups), n_cols))


def query_matrix(rev, groups):
    """리뷰 행 묶음 -> 쿼리 가중 행렬 (1 + log tf)."""
    q = (select_rows(groups, rev.shape[0]) @ rev).tocsr()
    q.data = (1.0 + np.log(q.data)).astype(np.float32)
    return q


def expansion_matrix(rev, item_groups, n_docs):
    """item_groups: {상품 인덱스: [리뷰 행 번호...]} -> (n_docs, V) 리뷰당 평균 tf."""
    groups = [[] for _ in range(n_docs)]
    for d, g in item_groups.items():
        groups[d] = list(g)
    return (select_rows(groups, rev.shape[0], normalize=True) @ rev).tocsr()


def build_weights(fields, field_w, k1, b, exp=None, exp_w=0.0):
    """문서 x 단어 BM25 가중치 행렬 (csr)."""
    tf = None
    for f, w in field_w.items():
        if w:
            tf = fields[f] * w if tf is None else tf + fields[f] * w
    if exp is not None and exp_w:
        tf = tf + exp * exp_w
    tf = tf.tocsr()
    tf.eliminate_zeros()
    n = tf.shape[0]
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(tf.sum(axis=1)).ravel()
    avgdl = dl.mean()
    rows = np.repeat(np.arange(n), np.diff(tf.indptr))
    t = tf.data
    norm = k1 * (1.0 - b + b * dl[rows] / avgdl)
    data = idf[tf.indices] * t * (k1 + 1.0) / (t + norm)
    return sp.csr_matrix((data.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape)


def search(W, Q, k=100, chunk=500, return_scores=False):
    """Q (nq,V) 와 W (n_docs,V) 의 점수로 top-k. 동점은 상품 번호 순."""
    WT = W.T.tocsr()
    tops, scs = [], []
    for s in range(0, Q.shape[0], chunk):
        S = (Q[s:s + chunk] @ WT).toarray()
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, axis=1)
        order = np.lexsort((part, -ps), axis=1)
        top = np.take_along_axis(part, order, axis=1)
        tops.append(top)
        if return_scores:
            scs.append(np.take_along_axis(S, top, axis=1))
    top = np.vstack(tops)
    return (top, np.vstack(scs)) if return_scores else top
