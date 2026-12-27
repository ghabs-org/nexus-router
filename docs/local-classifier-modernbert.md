# Local classifier foundation (ModernBERT)

This repo now has a **build/export scaffold** for a local router classifier based
on `answerdotai/ModernBERT-base`.

## Env split

We are intentionally keeping two different Python environments:

- **Runtime / production base:** `/home/ubuntu/.local/state/openclaw/venvs/memsearch`
  - good place for `onnxruntime` inference once a classifier artifact exists
  - should stay lean and focused on serving / routing
- **Build / export env:** `/home/ubuntu/.local/state/nexus-router/venvs/router-classifier-build`
  - used for training, Hugging Face model loading, and ONNX export
  - allowed to carry heavier packages like `torch`, `transformers`, and `optimum`

This keeps training/export concerns out of the production runtime.

## Shared HF cache

Both environments should reuse an external cache, not the workspace:

- `HF_HOME=/home/ubuntu/.cache/nexus-router/huggingface`
- `HUGGINGFACE_HUB_CACHE=/home/ubuntu/.cache/nexus-router/huggingface/hub`

The build scripts default to those paths.

## Labels

The v1 local classifier mirrors the router's existing top-level task labels:

- `coding`
- `code_review`
- `reasoning`
- `summarization`
- `fast_utility`
- `long_context`
- `vision`
- `general_chat`

Those constants live in `src/local_classifier_labels.py`.

## Training path

Prepare JSONL files under `artifacts/router-classifier/data/`:

- `train.jsonl`
- `eval.jsonl`

The nightly export also keeps `split_assignments.json` there. It records, by the hash of each text,
whether an example is for training or for testing, and that never changes. Keep this file: without it
the next export draws a new test set, which would contain texts the live model was trained on.

Then run:

```bash
source /home/ubuntu/.local/state/nexus-router/venvs/router-classifier-build/bin/activate
python scripts/train_router_classifier.py --dry-run
python scripts/train_router_classifier.py
```

The dry run validates labels, dataset shape, tokenizer/model loading, and output paths
without starting a training job.

## Export path

After training, export to ONNX with:

```bash
source /home/ubuntu/.local/state/nexus-router/venvs/router-classifier-build/bin/activate
python scripts/export_router_classifier_onnx.py \
  --checkpoint-dir artifacts/router-classifier/checkpoints \
  --onnx-dir artifacts/router-classifier/onnx
```

Then store the weights in 8 bits. The nightly job does this before its evaluation:

```bash
python scripts/compact_router_classifier.py SOURCE_DIR TARGET_DIR
```

Measured on 2026-12-23 with the 109 held-out messages, 2 cores:

| | Full | Compact |
|---|---|---|
| Correct | 86 | 86 (105 answers identical) |
| Macro F1 | 0.5677 | 0.5663 |
| File | 599 MB | 280 MB |
| Memory | 648 MB | 391 MB |
| Median CPU per message | 241 ms | 125 ms |

The router container may swap only 1 MB (`memswap_limit` is 1 MB above `mem_limit`): with a third of it swapped
out, the first message after an idle period took 43 seconds.

Expected production usage later:

1. build env fine-tunes ModernBERT and exports ONNX
2. ONNX artifact is copied/versioned as a router asset
3. runtime env (`memsearch`) loads the ONNX model with `onnxruntime`
4. router server now prefers the local classifier as the primary first-pass classifier when a valid ONNX artifact is present
5. existing heuristic + LLM classification paths remain as safe fallback layers for unavailable / low-confidence / ambiguous local cases

## Runtime behavior

The live routing stack now uses the local ONNX classifier first when the artifact is present and passes the runtime confidence gates.

Default runtime gates:

- global minimum confidence: `0.70`
- global minimum top-1 vs top-2 margin: `0.05`
- per-class recall gates (override global when lower):
  - `code_review`: confidence `0.55`, margin `0.02`
  - `long_context`: confidence `0.50`, margin `0.02`

If those gates are not met, the router falls through to heuristic and then LLM classification.

Training now supports class-weighted loss (`--class-weighting balanced`) so underrepresented labels (notably `code_review` and `long_context`) are upweighted without adding new labels.

Relevant env vars:

- `NEXUS_ROUTER_LOCAL_CLASSIFIER_DIR`
- `NEXUS_ROUTER_LOCAL_CLASSIFIER_MODEL_FILE`
- `NEXUS_ROUTER_LOCAL_CLASSIFIER_MIN_CONFIDENCE`
- `NEXUS_ROUTER_LOCAL_CLASSIFIER_MARGIN`
- `NEXUS_ROUTER_LOCAL_CLASSIFIER_MIN_CONFIDENCE_CODE_REVIEW`
- `NEXUS_ROUTER_LOCAL_CLASSIFIER_MIN_CONFIDENCE_LONG_CONTEXT`
- `NEXUS_ROUTER_LOCAL_CLASSIFIER_MARGIN_CODE_REVIEW`
- `NEXUS_ROUTER_LOCAL_CLASSIFIER_MARGIN_LONG_CONTEXT`
- `NEXUS_ROUTER_LOCAL_CLASSIFIER_MAX_LENGTH`
