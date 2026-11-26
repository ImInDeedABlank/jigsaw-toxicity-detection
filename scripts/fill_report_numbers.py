"""Fill the headline numbers in the report and README from the final JSONs.

The prose uses ``{{TOKEN}}`` placeholders for every number that depends on the
final GPU runs.  This script reads the two final result files, substitutes the
placeholders, and fails loudly if a token is left over -- which makes it
impossible to submit a report that still contains "{{BERT_TEST_AUC}}".

    python scripts/fill_report_numbers.py

It is deliberately idempotent-ish: if the files no longer contain any token it
reports that there was nothing to do (the numbers are then frozen in the source).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULT_FILES = {"bilstm": ROOT / "results" / "final_bilstm.json",
                "bert": ROOT / "results" / "final_bert.json"}
TARGETS = [ROOT / "report" / "report.md", ROOT / "README.md",
           ROOT / "results" / "SUMMARY.md"]

TOKEN_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def load_final(kind: str) -> dict:
    path = RESULT_FILES[kind]
    if not path.is_file():
        raise SystemExit(f"missing final result file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_values() -> dict[str, str]:
    values: dict[str, str] = {}
    finals = {kind: load_final(kind) for kind in RESULT_FILES}
    for kind, payload in finals.items():
        prefix = kind.upper()
        dev = payload["dev_metrics"]
        test = payload["test_metrics"]
        test_05 = payload.get("test_metrics_at_0.5") or {}
        values[f"{prefix}_DEV_AUC"] = f"{dev['mean_roc_auc']:.4f}"
        values[f"{prefix}_DEV_F1"] = f"{dev['macro_f1']:.4f}"
        values[f"{prefix}_TEST_AUC"] = f"{test['mean_roc_auc']:.4f}"
        values[f"{prefix}_TEST_F1"] = f"{test['macro_f1']:.4f}"
        values[f"{prefix}_TEST_F1_05"] = (
            f"{test_05['macro_f1']:.4f}" if test_05.get("macro_f1") is not None else "--"
        )
        for label in ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"):
            values[f"{prefix}_TEST_{label.upper()}_AUC"] = f"{test['per_label'][label]['roc_auc']:.4f}"
            values[f"{prefix}_TEST_{label.upper()}_F1"] = f"{test['per_label'][label]['f1']:.4f}"
            values[f"{prefix}_TEST_{label.upper()}_P"] = f"{test['per_label'][label]['precision']:.4f}"
            values[f"{prefix}_TEST_{label.upper()}_R"] = f"{test['per_label'][label]['recall']:.4f}"
            values[f"{prefix}_THRESH_{label.upper()}"] = f"{payload['thresholds'][label]:.2f}"
    # Convenience aliases used in the prose.
    values["BERT_THREAT_AUC"] = values["BERT_TEST_THREAT_AUC"]
    values["BILSTM_THREAT_AUC"] = values["BILSTM_TEST_THREAT_AUC"]
    values["BERT_IDENTITY_AUC"] = values["BERT_TEST_IDENTITY_HATE_AUC"]
    values["BILSTM_IDENTITY_AUC"] = values["BILSTM_TEST_IDENTITY_HATE_AUC"]
    values["BERT_THREAT_F1"] = values["BERT_TEST_THREAT_F1"]
    values["BILSTM_THREAT_F1"] = values["BILSTM_TEST_THREAT_F1"]
    values["BERT_IDENTITY_F1"] = values["BERT_TEST_IDENTITY_HATE_F1"]
    values["BILSTM_IDENTITY_F1"] = values["BILSTM_TEST_IDENTITY_HATE_F1"]

    # Signed deltas used in the discussion (BERT minus BiLSTM).
    def delta(key: str) -> str:
        return f"{float(values['BERT_' + key]) - float(values['BILSTM_' + key]):+.4f}"

    values["DELTA_TEST_AUC"] = delta("TEST_AUC")
    values["DELTA_TEST_F1"] = delta("TEST_F1")
    values["DELTA_THREAT_AUC"] = delta("TEST_THREAT_AUC")
    values["DELTA_THREAT_F1"] = delta("TEST_THREAT_F1")
    values["DELTA_IDENTITY_AUC"] = delta("TEST_IDENTITY_HATE_AUC")
    values["DELTA_IDENTITY_F1"] = delta("TEST_IDENTITY_HATE_F1")

    # Secondary comparison: the h128 baseline checkpoint scored on test.
    baseline_path = ROOT / "results" / "bilstm_baseline_test.json"
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        metrics = baseline["metrics"]
        values["BILSTM_BASELINE_TEST_AUC"] = f"{metrics['mean_roc_auc']:.4f}"
        values["BILSTM_BASELINE_TEST_F1"] = f"{metrics['macro_f1']:.4f}"
        values["BILSTM_BASELINE_TEST_F1_05"] = (
            f"{baseline['metrics_at_0.5']['macro_f1']:.4f}")
        values["BILSTM_BASELINE_THREAT_F1"] = f"{metrics['per_label']['threat']['f1']:.4f}"
        values["BILSTM_BASELINE_IDENTITY_F1"] = (
            f"{metrics['per_label']['identity_hate']['f1']:.4f}")

    # The class-weight cell at h256 is quoted in results/SUMMARY.md.
    cw_path = ROOT / "results" / "bilstm_h256_lr1e-3_cw.json"
    if cw_path.is_file():
        cw = json.loads(cw_path.read_text(encoding="utf-8"))
        values["BILSTM_H256_CW_F1_05"] = f"{cw['dev_metrics_at_0.5']['macro_f1']:.4f}"

    # Two targeted-grid cells that are quoted in the grid-section prose.
    for token, filename in (
        ("GRID_BERT_EP4", "bert_lr2e-5_ep4.json"),
        ("GRID_BERT_BS16", "bert_bs16_lr2e-5_ep2.json"),
    ):
        path = ROOT / "results" / filename
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            values[f"{token}_AUC"] = f"{payload['dev_metrics']['mean_roc_auc']:.4f}"
            values[f"{token}_F1"] = f"{payload['dev_metrics']['macro_f1']:.4f}"

    # The first single-shot DistilBERT run (2026-11-20) is kept for the
    # reproducibility statement: the regeneration run must not silently replace
    # the number the group first saw.
    first_run_path = ROOT / "results" / "final_bert_first_run.json"
    if first_run_path.is_file():
        first = json.loads(first_run_path.read_text(encoding="utf-8"))
        values["BERT_FIRST_TEST_AUC"] = f"{first['test_metrics']['mean_roc_auc']:.4f}"
        values["BERT_FIRST_TEST_F1"] = f"{first['test_metrics']['macro_f1']:.4f}"
        values["BERT_FIRST_TEST_IDENTITY_F1"] = (
            f"{first['test_metrics']['per_label']['identity_hate']['f1']:.4f}")
        new_auc = float(values["BERT_TEST_AUC"])
        new_f1 = float(values["BERT_TEST_F1"])
        values["BERT_REPRO_AUC_DIFF"] = f"{abs(new_auc - first['test_metrics']['mean_roc_auc']):.4f}"
        values["BERT_REPRO_F1_DIFF"] = f"{abs(new_f1 - first['test_metrics']['macro_f1']):.4f}"
    return values


def main() -> int:
    values = build_values()
    replacements = 0
    missing: dict[str, set[str]] = {}
    for target in TARGETS:
        if not target.is_file():
            continue
        text = target.read_text(encoding="utf-8")
        unresolved = set(TOKEN_RE.findall(text))
        if not unresolved:
            print(f"{target.name}: no placeholders, nothing to do")
            continue
        unknown = unresolved - set(values)
        if unknown:
            missing[target.name] = unknown
        for token in sorted(unresolved & set(values)):
            text = text.replace("{{" + token + "}}", values[token])
            replacements += 1
        target.write_text(text, encoding="utf-8")
        print(f"{target.name}: filled {len(unresolved & set(values))} placeholders")
    leftovers = set(TOKEN_RE.findall((ROOT / "report" / "report.md").read_text(encoding="utf-8")))
    leftovers |= set(TOKEN_RE.findall((ROOT / "README.md").read_text(encoding="utf-8")))
    if missing or leftovers:
        print("UNRESOLVED:", dict(missing), "leftovers:", sorted(leftovers))
        return 1
    print(f"done ({replacements} substitutions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
