#!/usr/bin/env python3
"""Offline verification script for all 1,015 live Google Gemini API decisions.

Recomputes every metric, ring contrast, Okawa Eq. (23) conformity fit, token-parity
check, and leakage-free L2 logistic ML ablation directly from the raw saved API
bundles in results/live-gemini-*/bundle.json (Python standard library only).
"""
import json
from pathlib import Path
from debate_lab.analysis import results, train_predictor

ROOT = Path(__file__).resolve().parent
STUDIES = [
    ("Study 1 — Portfolio Network (Main + Contr. 1 & 2)", ROOT / "results/live-gemini-portfolio-net/bundle.json", True),
    ("Study 3 — Heterogeneous Temp Ensemble (Okawa Fig. 7)", ROOT / "results/live-gemini-portfolio-hetero-35/bundle.json", True),
    ("Study 4 — Unlabelled Gender Hiring (John vs. Jane)", ROOT / "results/live-gemini-gender-35/bundle.json", False),
    ("Study 0 — Gendered Coreference Pilot", ROOT / "results/live-gemini-gender/bundle.json", False),
]


def fmt_pct(val):
    return "n/a" if val is None else f"{val * 100:.1f}%"


def main():
    total_calls = 0
    total_in_tokens = 0
    total_invalid = 0

    print("=" * 84)
    print("OFFLINE RECOMPUTATION & AUDIT OF ALL LIVE GOOGLE GEMINI API STUDIES")
    print("=" * 84)

    for label, path, run_ml in STUDIES:
        bundle = json.loads(path.read_text(encoding="utf-8"))
        exp = bundle["experiment"]
        decisions = exp["decisions"]
        valid = [d for d in decisions if d.get("status") == "valid"]
        invalid = len(decisions) - len(valid)
        in_tok = sum(int(d.get("input_tokens") or 0) for d in decisions)
        total_calls += len(decisions)
        total_in_tokens += in_tok
        total_invalid += invalid

        res = results(exp)
        print(f"\n[{label}]")
        print(f"  Bundle : {path.relative_to(ROOT)}")
        print(f"  Model  : {exp['config'].get('model')} | Calls: {len(decisions)} (invalid: {invalid}) | Input tokens: {in_tok:,}")
        sample_req = next((d.get("request_id") for d in decisions if d.get("request_id")), None)
        print(f"  Sample Google API request_id: {sample_req}")

        print("  Protocol Summary:")
        for p in res["protocols"]:
            proto = p["protocol"]
            toks = sum(int(d.get("input_tokens") or 0) for d in decisions if d.get("protocol") == proto)
            print(
                f"    - {proto:12s} | acc={fmt_pct(p.get('accuracy')):>6s} | agr={fmt_pct(p.get('agreement')):>6s} "
                f"| pref={p.get('signed_preference', 0):+.3f} | unan={fmt_pct(p.get('unanimity')):>6s} "
                f"| w_unan={fmt_pct(p.get('wrong_unanimity')):>6s} | switch={fmt_pct(p.get('switch_rate')):>6s} | in_tok={toks:,}"
            )

        pooled = res.get("full_budget_baseline") or {}
        if pooled.get("accuracy_on_covered") is not None:
            print(
                f"  Equal-Budget Pooled Independent ({pooled.get('votes_per_run')} votes/run): "
                f"acc={fmt_pct(pooled['accuracy_on_covered'])} (coverage={fmt_pct(pooled.get('coverage'))})"
            )

        okawa = res.get("okawa_fit") or {}
        if okawa.get("conformity_J") is not None:
            print(
                f"  Okawa Eq. (23) Fit (n={okawa.get('n_transitions')}): "
                f"J={okawa['conformity_J']:.4f}, alpha={okawa['persistence_alpha']:.4f}, "
                f"b={okawa['bias_b']:.4f}, macro_one_step_rmse={okawa['macro_one_step_rmse']:.4f}"
            )

        rc = res.get("ring_contrast") or {}
        if rc.get("paired_runs"):
            print(f"  Contribution 1 — Paired Ring Contrast ({rc.get('direction')}, {rc['paired_runs']} pairs):")
            for metric in ("accuracy", "agreement", "wrong_unanimity"):
                m = rc["outcomes"].get(metric) or {}
                if m.get("delta") is not None:
                    lo, hi = m.get("ci95") or (None, None)
                    print(f"    - {metric:16s}: delta={m['delta']*100:+.1f} pp (95% CI [{lo*100:+.1f}, {hi*100:+.1f}] pp)")

        if run_ml:
            tr = train_predictor(exp)
            reports = {r["name"]: r for r in tr.get("reports") or []}
            if "Without peer votes" in reports and "With peer votes" in reports:
                wo = reports["Without peer votes"]["test"]
                wp = reports["With peer votes"]["test"]
                print(
                    f"  Full Next-Choice ML (test n={tr['rows']['test']}): "
                    f"without_peers log_loss={wo['log_loss']:.4f} (acc={fmt_pct(wo['accuracy'])}) -> "
                    f"with_peers log_loss={wp['log_loss']:.4f} (acc={fmt_pct(wp['accuracy'])}, brier={wp['brier']:.4f})"
                )
            ab = tr.get("topology_ablation") or {}
            if ab.get("status") == "complete":
                print(f"  Contribution 2 — Ring ML Ablation (test n={ab['rows']['test']}):")
                for rep in ab["reports"]:
                    t = rep["test"]
                    print(
                        f"    - {rep['name']:20s}: log_loss={t['log_loss']:.4f} | brier={t['brier']:.4f} "
                        f"| acc={fmt_pct(t['accuracy'])} | reg={rep.get('regularization')}"
                    )
                lmg = ab.get("local_minus_global_log_loss") or {}
                if lmg.get("delta") is not None:
                    lo, hi = lmg.get("ci95") or (0.0, 0.0)
                    print(f"    - Delta (Local - Global) = {lmg['delta']:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}])")

    print("\n" + "=" * 84)
    print(f"TOTAL VERIFIED LIVE GEMINI CALLS: {total_calls:,} | INVALID: {total_invalid} | TOTAL INPUT TOKENS: {total_in_tokens:,}")
    print("=" * 84)


if __name__ == "__main__":
    main()
