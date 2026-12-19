#!/bin/bash
# 전체 파이프라인: BM25 -> proxy -> Dense 4종 -> RRF -> LightGBM 재정렬 -> 최종 제출 파일
#
# 사용법
#   bash run_all.sh              결과 파일이 이미 있는 단계는 건너뜀 (저장소의 중간 결과 재사용, CPU 로 충분)
#   bash run_all.sh --full       모든 단계를 처음부터 다시 실행 (Dense 학습에 CUDA GPU 필요)
#   bash run_all.sh --with_ce    크로스인코더 비교 실험(v6ce)까지 실행 (최종 제출에는 미사용, GPU 필요)
#   PY=python3 bash run_all.sh   파이썬 실행 파일 지정 (기본 python)
#
# 최종 제출 파일: outputs/submission_ltr_v6_a0.5.csv
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
FULL=0
WITH_CE=0
for a in "$@"; do
  case "$a" in
    --full) FULL=1 ;;
    --with_ce) WITH_CE=1 ;;
    *) echo "알 수 없는 옵션: $a"; exit 1 ;;
  esac
done

O=outputs
L=$O/logs
mkdir -p "$L"
export PYTHONIOENCODING=utf-8

step() { echo "=== $(date '+%F %T') $*"; }

# 실행이 필요하면 0: --full 이거나 결과 파일 중 하나라도 없을 때
need() {
  [ "$FULL" = 1 ] && return 0
  for f in "$@"; do [ -f "$O/$f" ] || return 0; done
  return 1
}

run() {  # run 로그이름 스크립트 [인자...]
  local name=$1; shift
  $PY -u "$@" 2>&1 | tee "$L/$name.log"
}

check_gpu() {
  $PY -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || {
    echo "!! 이 단계는 CUDA GPU 가 필요합니다. GPU 가 있는 환경에서 실행하거나, --full 없이 실행해 저장소의 결과를 재사용하세요."
    exit 1
  }
}

# 1) BM25 파라미터 탐색 (k1, b, 필드 가중치)
if need bm25_params.json; then step "BM25 파라미터 탐색"; run bm25_tune src/bm25_tune.py
else step "BM25 파라미터: 있음, 건너뜀"; fi

# 2) 테스트 정답 중 학습 상품 비율 alpha 추정
if need alpha.json; then step "alpha 추정"; run alpha src/alpha.py
else step "alpha: 있음, 건너뜀"; fi

# 3) seen/unseen proxy 분할과 BM25 확장 가중치별 proxy 후보
if need proxy_splits.json proxy_bm25.json proxy_bm25/rot2_w4.0_seen.npy; then step "proxy 평가"; run proxy src/proxy.py
else step "proxy: 있음, 건너뜀"; fi

# 4) BM25 후보 (검증, 학습부 하드 네거티브, 테스트)와 BM25 단독 제출 파일
if need bm25_val_top100.npy bm25_train_top50.npy bm25_test_top100.npy; then step "BM25 후보"; run bm25_run src/bm25_run.py
else step "BM25 후보: 있음, 건너뜀"; fi

# 5) Dense bi-encoder 4종 (순서 중요: e5/e5l/ctr 는 bert 후보를 하드 네거티브로 사용)
dense() {  # dense 이름 [dense.py 인자...]
  local n=$1; shift
  # 이후 단계가 쓰는 파일만 확인 (bert 는 하드 네거티브용 train_top50 도 필요)
  local fs=("${n}_val_top100.npy" "${n}_test_top100.npy" "${n}_proxy_rot0_top100.npy" "${n}_proxy_rot1_top100.npy" "${n}_proxy_rot2_top100.npy")
  [ "$n" = bert ] && fs+=("bert_train_top50.npy")
  if need "${fs[@]}"; then
    check_gpu
    step "Dense $n 학습"
    run "dense_$n" src/dense.py --name "$n" "$@"
  else step "Dense $n: 있음, 건너뜀"; fi
}
dense bert --model bert-base-uncased --neg bm25
dense e5   --model intfloat/e5-base --prefix e5 --neg bm25,bert
dense e5l  --model intfloat/e5-large --prefix e5 --neg bm25,bert --epochs 2 --no_epoch_eval
dense ctr  --model facebook/contriever-msmarco --neg bm25,bert --epochs 3 --enc_batch 512

# 6) RRF 결합 설정 선택 (5개 검색기, alpha 0.55/0.6/0.65 에서 minimax regret)
if need rrf_config.json; then
  step "RRF 설정 선택"
  run rrf src/rrf.py --lists bm25,bert,e5,e5l,ctr --alphas 0.55,0.6,0.65 --step 0.2
else step "RRF 설정: 있음, 건너뜀"; fi

# 7) (선택) 크로스인코더 비교 실험
#    저장소에는 채점 결과(ce_scores_*.npz)만 있고 모델 가중치는 없으므로, 점수 파일이 있으면 재사용한다.
if [ "$WITH_CE" = 1 ]; then
  if [ "$FULL" = 1 ] || ! ls $O/ce_scores_bm25_bert_e5_e5l_ctr_*.npz >/dev/null 2>&1; then
    check_gpu
    step "크로스인코더 후보 저장"
    run candidates src/candidates.py
    for f in 0 1; do
      # 가중치 없이 완료 표시(done.json)만 있으면 다시 학습
      [ -f "$O/ce_model_fold$f/config.json" ] || rm -f "$O/ce_model_fold$f/done.json"
      [ "$FULL" = 1 ] && rm -f "$O/ce_model_fold$f/done.json"
      step "크로스인코더 fold $f 학습"
      run "ce_train_fold$f" src/cross_encoder.py train --fold "$f"
    done
    C=$(ls -t $O/cands_bm25_bert_e5_e5l_ctr_*.npz | head -1)
    step "크로스인코더 채점: $C"
    run ce_score src/cross_encoder.py score --cands "$C"
  else step "크로스인코더 점수: 있음, 재사용"; fi
  step "재정렬 v6ce (크로스인코더 점수 포함)"
  run ltr_v6ce src/ltr.py --alphas 0.55,0.6,0.65 --a_train 0.5 --suffix v6ce
fi

# 8) 최종: LightGBM LambdaRank 재정렬 (62개 특징, 크로스인코더 미사용)
step "재정렬 v6 (최종)"
run ltr_v6 src/ltr.py --alphas 0.55,0.6,0.65 --a_train 0.5 --suffix v6 --no_ce

# 9) 보고서용 자료 (RRF 후보 파일이 필요)
if ! ls $O/cands_bm25_bert_e5_e5l_ctr_*.npz >/dev/null 2>&1 || [ "$FULL" = 1 ]; then
  step "RRF 후보 저장"; run candidates src/candidates.py
fi
# 보고서 자료 (단일 방법 제출 파일, 검색기별 검증 성능, 사례)
step "보고서 자료"
run report src/report.py --oof $O/ltr_oof_v6_a0.5.npz

step "완료. 최종 제출 파일: $O/submission_ltr_v6_a0.5.csv"
