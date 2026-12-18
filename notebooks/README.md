# Learning which clarification helps

A wish can leave out many details. Asking about an example may help the agent write the right code, while asking about an obvious type may waste a turn. These studies test whether a model can identify missing requirements, predict which question will help, and choose a generation strategy.

## Start here

Open a notebook in Colab or Jupyter and run all cells. The defaults run on CPU. They read the three adjacent data files from a checkout or fetch the required files from this repository and verify their SHA-256 hashes. No API keys or new generations are required. The standalone [E5 LoRA audit](e5_lora_audit.ipynb) is self-contained (embedded predictions); its defaults run on CPU and only its optional section 3 needs a GPU. The [v2 LoRA + neural value run](07_v2_lora_neural_value_a100.ipynb) needs an A100 (`MODE="smoke"` for a tiny check), fetches its inputs from the pinned repository commit, and its returned results are committed under `../results/analysis/v2-lora-value/`; the matched E5 rerun from [e5_lora_audit.ipynb](e5_lora_audit.ipynb) is under `../results/analysis/e5-matched/`.

| Notebook | What runs | Main finding |
| --- | --- | --- |
| [Detector training](final_detector.ipynb) | Check six sets of out-of-fold predictions. Set `RUN` to `tfidf`, `qwen`, `e5` or `all` to retrain. | E5 LoRA reaches 0.678 three-label macro-F1 versus 0.649 for the frozen E5 baseline. Qwen's MLP scores 0.638 versus 0.654 for its linear head. |
| [Question selection](final_value_policy.ipynb) | Train ridge, logistic and pairwise models on 400 task–category observations. Check P1 against the separately generated outcomes. | Logistic ranking gets 77 of 119 unequal pairs right versus 65 for fixed targeting. Only 33 wishes contribute unequal pairs. |
| [Gemini replication and critic](final_gemini_critic.ipynb) | Recompute nine Gemini 3.8 Flash conditions and fit a ridge critic across held-out pilot folds. | Selecting a strategy with the critic yields 78.0% success. Always using H3 gives 80.7%. This is an offline H5 probe. |
| [E5 LoRA audit](e5_lora_audit.ipynb) | Recompute E5 per-label error counts and a paired task bootstrap; section 3 is the controlled A100 comparison (`MODE="full"`). | Audit: error TP/FP 7/13 vs frozen 2/0; macro-F1 +0.029; bootstrap [−0.009, +0.066]. Matched A100 rerun: 0.668 vs 0.669; [−0.039, +0.044]. |
| [v2 LoRA + neural value](07_v2_lora_neural_value_a100.ipynb) | A100 run: rank-8 LoRA on Qwen3-Embedding-0.6B over the v2 500-task split (30 fits), and a LoRA value regressor on (wish + stub + category question) → single-category gain (5 folds). | v2 LoRA 0.787 (0.644 varying) vs frozen 0.819 (0.699); neural value 0.613 (73/119), top-1 80.7%, mean selected 78.6% vs logistic 0.647 (77/119), 80.7%, 78.3%. |

For local execution use Python 3.12, Jupyter, NumPy, SciPy, scikit-learn and PyTorch. The optional encoder runs install sentence-transformers, transformers and PEFT and download public checkpoints. Use a GPU for the 25 E5 adapter fits. Each fit updates 1,339,392 adapter parameters and a 2,307-parameter head. Hardware and library versions can affect a fresh fit.

## How to interpret the results

The detector study uses **500 R2b training wishes**. It drops the two near-constant targets and scores examples, constraints and error behaviour. At the 0.5 threshold, E5 LoRA finds seven of 85 error requirements with 13 false positives. The frozen E5 model finds two with zero false positives. Pooling and optimization also differ. These scores cannot establish the effect of adapters alone. The generation studies use the original R2b detector.

The question study uses **100 R2b pilot tasks** with Gemini 3.7 Flash. P1 changes the question set on 57 tasks, keeping H3's budget for each task. It reaches 81.3% pass@1 versus 80.0% for H3 and 83.7% for generic questions. The paired P1 minus H3 difference is +1.3 percentage points (95% task bootstrap interval −1.3 to +4.3). The improvement in ranking has yet to establish a pass-rate advantage.

The [milestone pilot](../results/runs/r2b-pilot/) reported 53.7% for targeted questions and 44.3% for generic questions. The [corrected v2 pilot](../results/runs/r3-pilot/) found 55.0% and 54.0%. The [300-task v2 held-out run](../results/runs/r4-heldout/) found 56.3% and 57.2%. Keep the R2b experiments separate from the v2 results. The [14B model swap](../results/runs/r5-qwen14b/) and [original Colab instructions](../COLAB.md) remain available.

## Data and provenance

- [detector_oof.json](detector_oof.json) contains the R2b training task IDs, smoothed wishes, labels, six probability matrices and reported metrics. Training order follows the frozen study's task list. Each wish matches the [public smoothing file](../results/runs/r2b-pilot/smoothing/wishes.jsonl). The combined archive's E5 LoRA entry was unusable. The separate original run file `oof_probs_e5_base_v2_lora.npz` supplied that matrix. Its labels and recomputed metrics match the study; the same recovered matrix is embedded in [e5_lora_audit.ipynb](e5_lora_audit.ipynb) for the offline per-label audit. Both EmbeddingGemma rows are summaries only.
- [pilot_outcomes.json](pilot_outcomes.json) stores per-task binary outcomes in sample order 0, 1, 2, plus detector scores, question choices, word counts and out-of-fold logistic scores. The 5,400 generation records comprise 1,200 Gemini 3.7 baselines (`r3-vertex-3p7flash`), 1,200 single questions (`r4-sc-37flash`), 300 P1 samples (`r4-p1-37flash`) and 2,700 Gemini 3.8 samples (`r3-vertex-3p8flash`). The partial 3.7 B3 arm is excluded. B2 and B2_any5 are two views of the same samples. Only the critic uses any-of-five as its B2 target.
- [pilot_qwen.npy](pilot_qwen.npy) contains 100 normalized, 1,024-dimensional float32 vectors in pilot record order. These are the original Qwen3-Embedding-0.6B features. The input hash covers the model, revision and ordered R2b wishes. The pipeline fits PCA separately inside each outer training fold.

The notebooks reproduce analyses from recorded outcomes. They do not rerun Gemini, expose raw conversations or require a particular cloud project. The returned outputs of `06` (matched rerun) and `07` are committed under `results/analysis/e5-matched/` and `results/analysis/v2-lora-value/`.
