"""Compact comparison of results/*.json for the experiment report (numbers only)."""
import glob
import json
import os
import sys

ORDER = ["bilstm_baseline", "bilstm_len128", "bilstm_len64", "bilstm_len32",
         "bilstm_posweight", "bert_baseline"]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(results_dir="results"):
    paths = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    rows = []
    for path in paths:
        d = load(path)
        name = os.path.basename(path)[:-5]
        cfg = d["config"]
        tuned = d["dev_metrics"]
        naive = d["dev_metrics_at_0.5"]
        pl = tuned["per_label"]
        rows.append(dict(
            name=name,
            max_len=cfg.get("max_len"),
            auc=tuned["mean_roc_auc"],
            f1=tuned["macro_f1"],
            f1_05=naive["macro_f1"],
            threat_auc=pl["threat"]["roc_auc"],
            idhate_auc=pl["identity_hate"]["roc_auc"],
            threat_f1=pl["threat"]["f1"],
            threat_thr=d["thresholds"]["threat"],
            threat_auc05=None,
            best_epoch=d["best_epoch"],
            runtime=d["runtime_s"],
            periods=d.get("epoch_periods_s"),
            pos_weight=cfg.get("pos_weight"),
            pw_values=cfg.get("pos_weight_values"),
            hist=[(h["epoch"], round(h["train_loss"], 4), round(h["dev"]["mean_roc_auc"], 4))
                  for h in d["history"]],
            n_params=cfg.get("n_params"),
            trunc=cfg.get("token_stats", {}).get("train_frac_truncated"),
            thresholds=d["thresholds"],
        ))
    order = {name: i for i, name in enumerate(ORDER)}
    rows.sort(key=lambda r: order.get(r["name"], 99))
    hdr = (f"{'run':<18}{'len':>4}{'AUC':>8}{'F1tune':>8}{'F1@.5':>8}"
           f"{'thrAUC':>8}{'idhAUC':>8}{'thrF1':>7}{'thr_th':>7}{'bestEp':>7}{'sec':>7}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['name']:<18}{r['max_len']:>4}{r['auc']:>8.4f}{r['f1']:>8.4f}"
              f"{r['f1_05']:>8.4f}{r['threat_auc']:>8.4f}{r['idhate_auc']:>8.4f}"
              f"{r['threat_f1']:>7.3f}{r['threat_thr']:>7.2f}{r['best_epoch']:>7}{r['runtime']:>7.1f}")
    print()
    for r in rows:
        print(f"{r['name']}: periods={r['periods']} trunc={r['trunc']}")
        print(f"  hist(epoch,loss,auc)={r['hist']}")
        print(f"  thr={r['thresholds']} pw={r['pos_weight']} {r['pw_values']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
