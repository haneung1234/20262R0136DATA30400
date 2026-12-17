## 1. 코드 실행 방법

과제를 진행하면서 여러 개의 py 코드로 다양한 실험을 했다.  
가벼운 실험은 로컬에서 돌렸고 GPU가 필요한 큰 모델은 ipynb와 .zip 파일로 Colab과 AWS에 올려 학습한 뒤 결과 파일만 가져왔다.  

그래서 실험 당시의 코드는 실행 환경이 서로 다르고 처음부터 끝까지 한 번에 이어지지 않기 때문에 실행 방법을 두 가지로 나눴다.  
(1)은 흩어져 있던 코드를 하나의 ipynb 파일로 모아 학습까지 처음부터 다시 할 수 있게 정리한 버전이다.  
(2)는 과제를 하면서 만든 코드와 그 코드로 미리 뽑아 둔 결과 파일을 그대로 써서 최종 제출 파일을 만드는 버전이다.


### (1) 전 과정 재학습

파일: `run_all.ipynb`  
결과폴더: `output_test/`  
하는 일: Dense 모델 학습을 포함해 모든 단계를 처음부터 실행한다. GPU가 필요하고 (AWS 제공) L4 GPU 기준 약 4시간이 걸린다.  
실행 방법:

```bash
pip install -r requirements.txt nbconvert ipykernel
PY=$(which python) nohup jupyter nbconvert --to notebook --execute run_all.ipynb --ExecutePreprocessor.kernel_name=python3 \
    --output-dir output_test --output run_all_executed.ipynb --ExecutePreprocessor.timeout=-1 > nb_run.log 2>&1 &
tail -f output_test/run.log
```

위의 명령어를 쓰거나 Jupyter 노트북에서 직접 순서대로 실행해도 된다.  
AWS에서 실제로 실행했을 때 재정렬 검증 R@10은 0.7579(원래 0.7558)이고 캐글 점수는 0.85285(원래 0.85396)였다.  
이는 GPU의 종류에 따라 학습이 조금 달라진 것 같으나 성능은 다르지 않다고 볼 수 있다.

### (2) 저장된 결과로 실행

파일: `run_all.sh`  
결과폴더: `outputs/`  
하는 일: `outputs/`에 저장된 BM25와 Dense 결과 파일을 그대로 쓰고 LightGBM부터 다시 돌려 최종 제출 파일 `outputs/submission_ltr_v6_a0.5.csv`를 만든다. CPU만 사용하며 약 17분이 걸린다.  
실행 방법:

```bash
pip install -r requirements.txt
bash run_all.sh
```

Windows에서는 Git Bash로 실행하고 파이썬 명령이 `python`이 아니면 `PY=py bash run_all.sh`처럼 지정한다.



## 2. 실행 순서(단계)

1. BM25 k1, b, 필드 가중치 탐색  
명령코드: `python src/bm25_tune.py`  
결과: `bm25_params.json`  
하는 일 + 결과 해석: BM25의 k1, b와 필드(title, store, features, description)별 가중치를 하나씩 바꿔 가며 검증 R@100이 가장 높은 조합을 찾는다. 기본값에서의 성능은 R@10 0.417, R@100 0.770이었는데, 설정값을 k1=6, b=1, 가중치 title 4 / store 3 / features 1 / description 1로 두었을 때 R@10 0.567, R@100 0.883까지 올랐다. 

2. 테스트 정답 중 학습 상품 비율 alpha 추정  
명령코드: `python src/alpha.py`  
결과: `alpha.json`  
하는 일 + 결과 해석: 테스트 정답 중 학습 데이터에 이미 나온 상품(seen)의 비율 alpha를 추정한다. 로컬에서 BM25 결과로 추정하니 약 0.29가 나왔지만 캐글 점수와 비교해 보니 실제로는 약 0.6이었다. 그래서 이후 단계에서는 alpha를 0.55~0.65로 두고 평가했다.

3. seen/unseen proxy 분할, BM25 리뷰 확장 가중치별 후보 생성  
명령코드: `python src/proxy.py`  
결과: `proxy_splits.json`, `proxy_bm25.json`, `proxy_bm25/`  
하는 일 + 결과 해석: 테스트처럼 seen/unseen 상품이 섞인 검증 세트를 만든다. 검증 쿼리 리뷰 5개 중 3개는 쿼리로 쓰고 나머지 2개는 정답 상품에 붙이거나(seen) 붙이지 않는다(unseen). 학습 리뷰를 상품 문서에 붙이는 비중(w)을 키우면 seen은 R@10이 0.46에서 0.59로 오르고 unseen은 0.46에서 0.39로 떨어졌다. 

4. BM25 후보 생성 (검증, 학습 하드 네거티브, 테스트)  
명령코드: `python src/bm25_run.py`  
결과: `bm25_val_top100.npy`, `bm25_train_top50.npy`, `bm25_test_top100.npy`, `submission_bm25.csv`  
하는 일 + 결과 해석: 확정된 BM25로 검증, 학습, 테스트 쿼리의 후보를 뽑고, 학습 쿼리 후보 top-50은 Dense 모델 학습에서 하드 네거티브로 쓴다. 검증 R@10 0.567, R@100 0.883이고 BM25 단독 제출의 캐글 점수는 0.62755이다.

5. BERT bi-encoder 학습 (GPU)  
명령코드: `python src/dense.py --name bert --model bert-base-uncased --neg bm25`  
결과: `bert_*.npy`  
하는 일 + 결과 해석: 리뷰와 상품을 같은 벡터 공간에 넣도록 BERT를 InfoNCE로 학습한다. 학습 전에는 검증 R@10이 0.021로 검색을 거의 못 했지만 3에폭 학습 후 0.4665(R@100 0.854)까지 올랐다. 다만 BM25보다 낮아서(캐글 0.52814) 한계가 있다.

6. e5-base v1 학습 (GPU)  
명령코드: `python src/dense.py --name e5 --model intfloat/e5-base --prefix e5 --neg bm25,bert`  
결과: `e5_*.npy`  
하는 일 + 결과 해석: e5-base를 학습한다. 하드 네거티브는 BM25와 BERT 후보를 같이 쓴다. 학습 전 R@10 0.35에서 학습 후 0.6485(R@100 0.937)로 올라 BM25를 넘었고 캐글 점수는 0.69926이다.

7. e5-large v1 학습 (GPU)  
명령코드: `python src/dense.py --name e5l --model intfloat/e5-large --prefix e5 --neg bm25,bert --epochs 2 --no_epoch_eval`  
결과: `e5l_*.npy`  
하는 일 + 결과 해석: e5-large를 학습한다. 검증 R@10 0.6755, R@100 0.944, 캐글 0.71960으로 단일 검색기 중 가장 좋다.

8. Contriever 학습 (GPU)  
명령코드: `python src/dense.py --name ctr --model facebook/contriever-msmarco --neg bm25,bert --epochs 3 --enc_batch 512`  
결과: `ctr_*.npy`  
하는 일 + 결과 해석: Contriever를 학습한다. 학습 전 R@10 0.376에서 0.652(R@100 0.935)로 올랐고 캐글 점수는 0.68526이다. 점수는 e5-large보다 낮지만 다른 종류의 오류를 내기 때문에 결합할 때 도움이 된다고 판단해서 사용했다.

9. RRF 가중치, k, BM25 확장 가중치 선택  
명령코드: `python src/rrf.py --lists bm25,bert,e5,e5l,ctr --alphas 0.55,0.6,0.65 --step 0.2`  
결과: `rrf_config.json`  
하는 일 + 결과 해석: 검색기 5개의 순위를 RRF로 합친다. 가중치, k, BM25 확장 가중치는 alpha 0.55 / 0.6 / 0.65 모두에서 손해가 가장 작은 값으로 골랐다. 선택된 설정은 bm25 0.2, bert 0.2, e5 0.0, e5l 0.4, ctr 0.2, k=10, 확장 4.0이다. e5-base는 e5-large와 겹치기 때문에 가중치가 0이다. 검증 R@10 0.7185, R@100 0.9555로 단일 검색기보다 크게 좋아졌고 캐글 점수는 0.76654이다.

10. 확정된 RRF 설정으로 후보 top-100 저장  
명령코드: `python src/candidates.py`  
결과: `cands_*.npz`  
하는 일 + 결과 해석: 선택된 RRF 설정으로 top-100을 저장했고 정답이 top-100 안에 들어오는 비율(proxy test-like R@100)은 약 0.91이다.

11. LightGBM 재정렬, 최종 제출 파일 생성  
명령코드: `python src/ltr.py --alphas 0.55,0.6,0.65 --a_train 0.5 --suffix v6 --no_ce`  
결과: `submission_ltr_v6_a0.5.csv`  
하는 일 + 결과 해석: RRF 후보 100개마다 62개 특징을 만들고 LightGBM LambdaRank로 다시 순위를 매긴다. 5-fold 검증에서 test-like R@10(alpha 0.6)이 RRF 순서의 0.627에서 0.756으로 올랐고(seen 0.810, unseen 0.674) 최종 제출 파일의 캐글 점수는 0.85396이다. 중요도가 높은 특징은 RRF 점수와 순위였고 그 다음이 리뷰 작성 시점 특징이었다. 여기에는 쿼리 리뷰의 작성 기간이 상품에 달린 기존 리뷰의 기간과 얼마나 겹치는지(span_overlap), 작성 시점이 얼마나 가까운지(gap) 등이 있다. 같은 상품의 리뷰는 비슷한 시기에 몰려 달린다는 점을 이용한 특징이다.



## 3. 간단 정리/요약

### 1단계: 후보 생성

- **BM25**
  - 필드 가중 BM25: k1=6, b=1, 가중치는 title 4, store 3, features 1, description 1
  - 학습 리뷰를 상품 문서에 붙여 문서를 확장. 확장 필드는 리뷰당 평균 tf로 정규화
- **Dense**
  - BERT, e5-base v1, e5-large v1, Contriever(msmarco)를 InfoNCE로 학습
  - 설정: τ=0.05, in-batch 네거티브 + 하드 네거티브 3개, 같은 상품 마스킹, mean pooling
  - 쿼리 임베딩 = 리뷰별 임베딩의 평균
  - 학습할 때는 쿼리마다 리뷰 3~5개를 무작위로 써서 리뷰 개수 변화에 강하게 만듦
- **RRF**
  - 점수: `Σ w_r / (k + rank_r)`
  - 최종 설정: 가중치 bm25 0.2, bert 0.2, e5 0.0, e5l 0.4, ctr 0.2, k=10, BM25 확장 가중치 4.0

### seen/unseen proxy 검증

- 테스트 정답의 약 60%는 학습 데이터에 이미 리뷰가 있는 상품(seen)임
- 이를 흉내 내려고 검증 쿼리에서 리뷰 3개만 쿼리로 쓰고, 나머지 2개를 정답 상품 문서에 붙이는 조건(seen)과 붙이지 않는 조건(unseen)을 만듦
- 두 조건은 `alpha·seen + (1-alpha)·unseen`으로 합쳐 평가 (회전 3번)
- 설정: alpha 0.55 / 0.6 / 0.65 모두에서 손해가 가장 작은 값(minimax regret)으로 선택

### 2단계: 재정렬

- LightGBM LambdaRank로 RRF 후보 100개의 순위를 다시 매김. 쿼리(리뷰 묶음)와 후보 상품 한 쌍마다 아래 62개 특징을 계산
  - 검색기 순위 (7개)
  - BM25 점수 (9개)
  - 리뷰별 BM25 (4개)
  - 상품 정보와 카테고리 (6개)
  - 기존 리뷰와의 유사도 (2개)
  - 어휘 일치 (11개)
  - 리뷰 메타데이터 (16개)
  - 스토어·카테고리 시점 (7개)
- 중요도(gain)가 높은 특징은 `rrf_score`, `rrf_rank`, `span_overlap`, `gap_nearest_logd`, `gap_min_logd`, `rank_e5`, `bm25_exp_rel` 순
- 5-fold out-of-fold로 평가하고 최종 라운드 수는 early stopping 평균의 1.1배(158)로 정함
