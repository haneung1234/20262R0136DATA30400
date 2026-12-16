"""AWS 업로드용 aws_upload.zip 생성 (코드 + 데이터 + 재사용할 중간 결과)."""
import glob
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = "outputs/"
FILES = (["aws_run.sh", "catalog.json", "train_gold.json", "test_queries.json"]
         + [f"src/{f}" for f in ("common.py", "bm25.py", "proxy.py", "dense.py", "rrf.py", "candidates.py",
                                 "cross_encoder.py")]
         + [O + f for f in ("bm25_params.json", "alpha.json", "proxy_splits.json", "bm25_train_top50.npy",
                            "bert_train_top50.npy", "bm25_val_top100.npy", "bert_val_top100.npy",
                            "bert_test_top100.npy", "e5_val_top100.npy", "e5_test_top100.npy",
                            "cache/bm25_matrices.pkl")]
         + [O + f"{n}_proxy_rot{r}_top100.npy" for n in ("bert", "e5") for r in range(3)])
GLOBS = [O + "proxy_bm25/*.npy"]


def main():
    out = os.path.join(ROOT, "aws_upload.zip")
    paths = FILES + sorted(p for g in GLOBS for p in (os.path.relpath(x, ROOT).replace(os.sep, "/")
                                                     for x in glob.glob(os.path.join(ROOT, g))))
    missing = [p for p in paths if not os.path.exists(os.path.join(ROOT, p))]
    if missing:
        raise SystemExit(f"없는 파일: {missing}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            if p.endswith(".sh"):                         # 윈도 줄바꿈이 섞이지 않게 LF 로 저장
                z.writestr(p, open(os.path.join(ROOT, p), "rb").read().replace(b"\r\n", b"\n"))
            else:
                z.write(os.path.join(ROOT, p), p)
    print(f"{out}: 파일 {len(paths)}개, {os.path.getsize(out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
