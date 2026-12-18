#!/usr/bin/env python3
"""Merge the three-label architecture-study runs into metrics_final.json (report Table 3)."""

import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "results/analysis/arch-study"
frozen = json.loads((D / "metrics_frozen.json").read_text())
allm = json.loads((D / "metrics_all.json").read_text())["methods"]
lora = json.loads((D / "metrics_e5_base_v2_lora.json").read_text())["methods"]["e5_base_v2_lora"]
gemma_mlp = json.loads((D / "metrics_embeddinggemma2_mlp.json").read_text())["methods"][
    "embeddinggemma2_mlp"
]
methods = {
    "prior": frozen["methods"]["prior"],
    "tfidf": frozen["methods"]["tfidf"],
    "qwen_linear": frozen["methods"]["qwen_linear"],
    "qwen_mlp": frozen["methods"]["qwen_mlp"],
    "embeddinggemma2_linear": allm["embeddinggemma2_linear"],
    "embeddinggemma2_mlp": gemma_mlp,
    "e5_base_v2_linear": frozen["methods"]["e5_base_v2_linear"],
    "e5_base_v2_lora": lora,
}
out = {
    "labels": frozen["labels"],
    "seed": frozen["seed"],
    "folds": frozen["folds"],
    "protocol": (
        "three-label OOF (examples, constraints, error_behaviour); "
        "KFold(5, shuffle, seed 20261121) with inner-fold selection and Platt calibration"
    ),
    "excluded": [
        "MiniLM, BGE, DeBERTa, ModernBERT, GTE (per request)",
        (
            "encoders: Qwen3-Embedding-0.6B, EmbeddingGemma-2, E5-base-v2; "
            "E5 has a linear baseline and a LoRA row"
        ),
    ],
    "methods": {
        k: {
            kk: vv
            for kk, vv in v.items()
            if kk
            in ("macro_f1_3", "macro_f1_5", "f1", "auroc", "brier", "ece", "seconds", "config")
        }
        for k, v in methods.items()
    },
}
(D / "metrics_final.json").write_text(json.dumps(out, indent=1))
print("wrote", D / "metrics_final.json")
