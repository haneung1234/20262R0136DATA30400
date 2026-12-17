## 1. How to run

During the project I ran a lot of experiments with several py scripts.  
Small ones were run locally. Bigger models that needed a GPU were packed as ipynb / .zip files, trained on Colab and AWS, and only the result files were brought back.  

Because of this, the original scripts were run in different environments and they don't connect into one pipeline from start to end. So there are two ways to run the code.  
(1) collects the scattered code into one ipynb file so everything, including training, can be rerun from scratch.  
(2) uses the scripts I wrote during the project together with the result files that were already produced, and builds the final submission from them.


### (1) Full retraining

File: `run_all.ipynb`  
Output folder: `output_test/`  
What it does: runs every step from scratch, including dense model training. Needs a GPU (AWS) and takes about 4 hours on an L4 GPU.  
How to run:

```bash
pip install -r requirements.txt nbconvert ipykernel
PY=$(which python) nohup jupyter nbconvert --to notebook --execute run_all.ipynb --ExecutePreprocessor.kernel_name=python3 \
    --output-dir output_test --output run_all_executed.ipynb --ExecutePreprocessor.timeout=-1 > nb_run.log 2>&1 &
tail -f output_test/run.log
```

You can also open the notebook in Jupyter and run the cells in order.  
The executed notebook is saved as `output_test/run_all_executed.ipynb`, and the last cell compares the results with `outputs/`.  
When I actually ran it on an AWS L4, the reranker validation R@10 was 0.7579 (original 0.7558) and the Kaggle score was 0.85285 (original 0.85396).  
Training seems to change a little depending on the GPU type, but the performance is basically the same.

### (2) Run with saved results

File: `run_all.sh`  
Output folder: `outputs/`  
What it does: reuses the BM25 and dense result files saved in `outputs/`, reruns from the LightGBM step, and builds the final submission `outputs/submission_ltr_v6_a0.5.csv`. CPU only, about 17 minutes.  
How to run:

```bash
pip install -r requirements.txt
bash run_all.sh
```

When run on a freshly cloned repo, the generated submission was exactly the same as the actual submission (Kaggle 0.85396).  
On Windows, run it with Git Bash. If the python command is not `python`, set it like `PY=py bash run_all.sh`.



## 2. Steps

1. BM25 k1, b, field weight search  
Command: `python src/bm25_tune.py`  
Output: `bm25_params.json`  
What it does + results: changes BM25 k1, b and the weight of each field (title, store, features, description) one at a time and finds the combination with the best validation R@100. With the default setting it was R@10 0.417, R@100 0.770, and with k1=6, b=1, weights title 4 / store 3 / features 1 / description 1 it went up to R@10 0.567, R@100 0.883.

2. Estimating alpha (share of train items among test answers)  
Command: `python src/alpha.py`  
Output: `alpha.json`  
What it does + results: estimates alpha, the share of test answers that already appear in the training data (seen). The local estimate from BM25 results was about 0.29, but comparing with Kaggle scores the real value was about 0.6. So in later steps alpha was set to 0.55~0.65 for evaluation.

3. seen/unseen proxy split, BM25 candidates for each review expansion weight  
Command: `python src/proxy.py`  
Output: `proxy_splits.json`, `proxy_bm25.json`, `proxy_bm25/`  
What it does + results: builds a validation set that mixes seen/unseen items like the test set. Out of the 5 reviews of a validation query, 3 are used as the query and the other 2 are either attached to the answer item (seen) or not (unseen). As the weight of attaching training reviews to item documents (w) increases, seen R@10 goes up from 0.46 to 0.59 and unseen drops from 0.46 to 0.39.

4. BM25 candidates (validation, training hard negatives, test)  
Command: `python src/bm25_run.py`  
Output: `bm25_val_top100.npy`, `bm25_train_top50.npy`, `bm25_test_top100.npy`, `submission_bm25.csv`  
What it does + results: gets candidates for validation, training and test queries with the final BM25. The top-50 candidates of training queries are used as hard negatives for dense model training. Validation R@10 0.567, R@100 0.883, and the Kaggle score of BM25 alone is 0.62755.

5. BERT bi-encoder training (GPU)  
Command: `python src/dense.py --name bert --model bert-base-uncased --neg bm25`  
Output: `bert_*.npy`  
What it does + results: trains BERT with InfoNCE so that reviews and items go into the same vector space. Before training the validation R@10 was 0.021, so it could barely search, but after 3 epochs it reached 0.4665 (R@100 0.854). Still lower than BM25 (Kaggle 0.52814), so it has limits.

6. e5-base v1 training (GPU)  
Command: `python src/dense.py --name e5 --model intfloat/e5-base --prefix e5 --neg bm25,bert`  
Output: `e5_*.npy`  
What it does + results: trains e5-base, which is pretrained for retrieval, the same way, using both BM25 and BERT candidates as hard negatives. R@10 went from 0.35 before training to 0.6485 (R@100 0.937) after, beating BM25. Kaggle score is 0.69926.

7. e5-large v1 training (GPU)  
Command: `python src/dense.py --name e5l --model intfloat/e5-large --prefix e5 --neg bm25,bert --epochs 2 --no_epoch_eval`  
Output: `e5l_*.npy`  
What it does + results: trains e5-large for 2 epochs. Validation R@10 0.6755, R@100 0.944, Kaggle 0.71960, the best among single retrievers.

8. Contriever training (GPU)  
Command: `python src/dense.py --name ctr --model facebook/contriever-msmarco --neg bm25,bert --epochs 3 --enc_batch 512`  
Output: `ctr_*.npy`  
What it does + results: trains Contriever. R@10 went from 0.376 before training to 0.652 (R@100 0.935), Kaggle score 0.68526. It scores lower than e5-large but makes different kinds of mistakes, so I used it because it should help when combining.

9. Choosing RRF weights, k, BM25 expansion weight  
Command: `python src/rrf.py --lists bm25,bert,e5,e5l,ctr --alphas 0.55,0.6,0.65 --step 0.2`  
Output: `rrf_config.json`  
What it does + results: combines the rankings of the 5 retrievers with RRF. The weights, k and BM25 expansion weight were chosen as the values with the smallest loss across alpha 0.55 / 0.6 / 0.65. The chosen setting is bm25 0.2, bert 0.2, e5 0.0, e5l 0.4, ctr 0.2, k=10, expansion 4.0. e5-base overlaps with e5-large, so its weight is 0. Validation R@10 0.7185, R@100 0.9555, a big improvement over single retrievers, and the Kaggle score is 0.76654.

10. Saving top-100 candidates with the final RRF setting  
Command: `python src/candidates.py`  
Output: `cands_*.npz`  
What it does + results: saves top-100 candidates for the 12000 proxy validation groups and the test queries using the chosen RRF setting. The share of answers inside the top-100 (proxy test-like R@100) is about 0.91.

11. LightGBM reranking, final submission  
Command: `python src/ltr.py --alphas 0.55,0.6,0.65 --a_train 0.5 --suffix v6 --no_ce`  
Output: `submission_ltr_v6_a0.5.csv`  
What it does + results: makes 62 features for each of the 100 RRF candidates and reranks them with LightGBM LambdaRank. In 5-fold validation, test-like R@10 (alpha 0.6) went up from 0.627 (RRF order) to 0.756 (seen 0.810, unseen 0.674), and the Kaggle score of the final submission is 0.85396. The most important features were the RRF score and rank, followed by review time features. These include how much the writing period of the query reviews overlaps with the existing reviews of the item (span_overlap) and how close the writing times are (gap). They use the fact that reviews of the same item tend to come in around the same time.



## 3. Summary

### Stage 1: candidate generation

- **BM25**
  - Field-weighted BM25: k1=6, b=1, weights title 4, store 3, features 1, description 1
  - Item documents are expanded with training reviews. The expansion field is normalized by average tf per review
- **Dense**
  - BERT, e5-base v1, e5-large v1, Contriever (msmarco) trained with InfoNCE
  - Setting: τ=0.05, in-batch negatives + 3 hard negatives, same-item masking, mean pooling
  - Query embedding = mean of per-review embeddings
  - During training each query uses 3~5 random reviews, so it is robust to the number of reviews
- **RRF**
  - Score: `Σ w_r / (k + rank_r)`
  - Final setting: weights bm25 0.2, bert 0.2, e5 0.0, e5l 0.4, ctr 0.2, k=10, BM25 expansion weight 4.0

### seen/unseen proxy validation

- About 60% of the test answers are items that already have reviews in the training data (seen)
- To mimic this, validation queries use only 3 reviews, and the other 2 are either attached to the answer item document (seen) or not (unseen)
- The two conditions are combined as `alpha·seen + (1-alpha)·unseen` (3 rotations)
- Setting: chosen as the value with the smallest loss across alpha 0.55 / 0.6 / 0.65 (minimax regret)

### Stage 2: reranking

- LightGBM LambdaRank reranks the 100 RRF candidates. For each (query, candidate item) pair, the 62 features below are computed
  - Retriever ranks (7)
  - BM25 scores (9)
  - Per-review BM25 (4)
  - Item info and category (6)
  - Similarity to existing reviews (2)
  - Lexical match (11)
  - Review metadata (16)
  - Store / category time (7)
- Features with high importance (gain): `rrf_score`, `rrf_rank`, `span_overlap`, `gap_nearest_logd`, `gap_min_logd`, `rank_e5`, `bm25_exp_rel`, in that order
- Evaluated with 5-fold out-of-fold, and the final number of rounds is 1.1x the average early stopping round (158)
