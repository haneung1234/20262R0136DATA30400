#!/bin/bash
# AWS GPU 작업: 크로스인코더 학습 -> e5-large, contriever 학습 -> RRF -> 후보 저장 -> 크로스인코더 채점
# 결과가 이미 있는 단계는 건너뛴다. 사용법: nohup bash aws_run.sh > aws_run.log 2>&1 &
set -u
cd "$(dirname "$0")"
L=outputs/aws_logs
mkdir -p "$L"
PY=${PY:-python}
step() { echo "=== $(date '+%F %T') $*"; }

step "환경 확인"
if ! $PY -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "torch+CUDA 가 있는 python 이 아닙니다. 예: source activate pytorch_p310 후 다시 실행 (또는 PY=경로 bash aws_run.sh)"
  exit 1
fi
$PY -m pip install -q lightgbm nltk scikit-learn scipy "transformers>=4.40" 2>&1 | grep -v -i notice
$PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"

# 1) 크로스인코더 학습
for f in 0 1; do
  if [ -f outputs/ce_model_fold$f/done.json ]; then step "CE fold $f: 이미 있음"; continue; fi
  step "CE fold $f 학습"
  $PY -u src/cross_encoder.py train --fold $f > $L/ce_train_fold$f.log 2>&1 || echo "!! CE fold $f 실패 ($L/ce_train_fold$f.log)"
done

# 2) e5-large v1 (실패해도 다음 단계 진행)
if [ -f outputs/e5l_proxy_rot2_top100.npy ]; then step "e5-large: 이미 있음"; else
  step "e5-large v1 학습"
  $PY -u src/dense.py --name e5l --model intfloat/e5-large --prefix e5 --neg bm25,bert --epochs 2 \
      --no_epoch_eval --enc_batch 256 > $L/e5l.log 2>&1 || echo "!! e5-large 실패 ($L/e5l.log)"
fi

# 3) contriever-msmarco
if [ -f outputs/ctr_proxy_rot2_top100.npy ]; then step "contriever: 이미 있음"; else
  step "contriever-msmarco 학습"
  $PY -u src/dense.py --name ctr --model facebook/contriever-msmarco --neg bm25,bert --epochs 3 \
      --enc_batch 512 > $L/ctr.log 2>&1 || echo "!! contriever 실패 ($L/ctr.log)"
fi

# 4) RRF (성공한 검색기만 포함)
LISTS=bm25,bert,e5
STEP=0.1
for n in e5l ctr; do [ -f outputs/${n}_proxy_rot2_top100.npy ] && LISTS=$LISTS,$n; done
[ "$(echo $LISTS | tr ',' '\n' | wc -l)" -ge 5 ] && STEP=0.2
step "RRF 재선택: $LISTS (step $STEP)"
$PY -u src/rrf.py --lists $LISTS --alphas 0.55,0.6,0.65 --step $STEP > $L/rrf.log 2>&1 || { echo "!! RRF 실패"; exit 1; }
grep -a "선택" $L/rrf.log

# 5) 후보 저장
step "후보 저장"
$PY -u src/candidates.py > $L/candidates.log 2>&1 || { echo "!! candidates 실패"; exit 1; }
C=$(ls -t outputs/cands_*.npz | head -1)
echo "후보 파일: $C"

# 6) 크로스인코더 채점
if [ -f outputs/ce_model_fold0/done.json ] && [ -f outputs/ce_model_fold1/done.json ]; then
  step "CE 채점"
  $PY -u src/cross_encoder.py score --cands "$C" > $L/ce_score.log 2>&1 || echo "!! CE 채점 실패 ($L/ce_score.log)"
fi

# 7) 결과 묶기
step "결과 묶기"
tar czf aws_results.tar.gz outputs/e5l_* outputs/ctr_* outputs/rrf_config.json outputs/rrf.log \
    outputs/cands_*.npz outputs/ce_scores_*.npz outputs/ce_model_fold*/done.json "$L" 2>/dev/null
ls -lh aws_results.tar.gz
step "완료 - aws_results.tar.gz 를 내려받고 인스턴스를 중지하세요"
