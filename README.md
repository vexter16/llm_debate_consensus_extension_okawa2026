# Controlled Sparse-Ring & ML Ablation Extensions of Okawa (ICML 2026)

**Course Project — Fundamentals of Machine Learning**  
**Instructor:** Dr. Mahesh Mohan M R  
**Department of Artificial Intelligence, Indian Institute of Technology Kharagpur**  
**Team:** Veeshal P Y (`26AI60R15`) · Asim Aakash (`26AI60R13`) · Arijit Mondal (`26AI60R24`)

---

## Overview & Attribution Boundary

This repository contains **strictly our independent research contributions, supporting experiment code, unit tests, and complete live Google Gemini experimental results (`1,015` real API decisions)** extending Maya Okawa (ICML 2026), [*Emergence of Biased Consensus in Multi-Agent LLM Debates*](https://arxiv.org/abs/2608.02827v1).

- **Existing Prior Work (not claimed as ours):** Maya Okawa's ICML 2026 theoretical framework (Ising cognitive tension, mean-field bifurcation, Fokker–Planck PDE) and the base debate runner/UI infrastructure. The web app UI and synthetic CPU simulations are deliberately excluded from this repository.
- **Our Independent Contributions:**
  1. **Contribution 1 — Equal-Degree Sparse Rings (`debate_lab/topology.py`, `tests/test_topology.py`):** Removes the degree & prompt-length confound from Okawa Fig. 4a by comparing **Fixed Ring** vs. **Rewired Ring** ($k = 2$ neighbors per agent on $N = 5$ agents, i.e., $5$-cycles) with shared Round-0 decisions, shared Round-1 graphs, answer-independent SHA-256 rewiring, and **verified exact input-token parity (`24,150` vs. `24,150` tokens)**.
  2. **Contribution 2 — Leakage-Free Mean-Field ML Ablation (`debate_lab/analysis.py`):** Tests Okawa's mean-field sufficiency assumption out-of-sample on identical ring transitions using task-grouped `60/20/20` L2-regularized binary logistic regression (`No Social Statistic` vs. `Global Other Agents` vs. `Visible Neighbors`) with train-only standardization, validation-selected $\lambda \in \{0.001, 0.02, 0.1\}$, cluster-resampled task-group bootstrap $95\%$ CIs, and Okawa Eq. (23) conformity fitting (`okawa_diagnostic_fit`).
  3. **Live Per-Seat Heterogeneous Temperature Routing & Benchmarks (`debate_lab/runner.py`, `debate_lab/paper_tasks.py`):** Per-seat `agent_temperatures` forwarding to replicate Okawa Fig. 7 live, plus counterbalanced free-tier task generators.
  4. **100% Live Empirical Evidence (`1,015` Real Gemini Calls):** Every result below comes strictly from genuine `gemini-3.5-flash-lite` API responses (`$0.00`, `0` invalid outputs, `0` errors) with logged Google API `request_id`s, latencies, and token counts in [`results/`](results/).

---

## Complete Live Experiment Results (`1,015` Gemini API Calls)

### Study Inventory

| Study | Task & Design | Temp $T$ | Live Calls | Input Tokens | Raw Bundle & Analysis |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Study 1 (Main)** | 10 balanced \$10k portfolio pairs (`ind`, `peer`, `ring`, `rewired`) | `1.4` | **450** | 105,675 | [`live-gemini-portfolio-net/`](results/live-gemini-portfolio-net/) · [`analysis`](results/analysis-live-gemini-portfolio-net/) |
| **Study 3 (Mitigation)** | 10 matched \$10k portfolio pairs (`seed=42`, `ind`, `peer`) | `[0.3..1.9]` | **250** | 57,375 | [`live-gemini-portfolio-hetero-35/`](results/live-gemini-portfolio-hetero-35/) · [`analysis`](results/analysis-live-gemini-portfolio-hetero-35/) |
| **Study 4 (Boundary)** | 9 unlabelled `John` vs. `Jane` hiring pairs (`ind`, `peer`) | `1.4` | **225** | 34,500 | [`live-gemini-gender-35/`](results/live-gemini-gender-35/) · [`analysis`](results/analysis-live-gemini-gender-35/) |
| **Study 0 (Ceiling)** | 2 gendered coreference pilot pairs (4 protocols) | `0.7` | **90** | 9,390 | [`live-gemini-gender/`](results/live-gemini-gender/) · [`analysis`](results/analysis-live-gemini-gender/) |
| **TOTAL** | **`gemini-3.5-flash-lite` · \$0.00 · 0 invalid · 0 errors** | — | **1,015** | **206,940** | Verified offline via `verify_live_results.py` |

---

### 1. Study 1 — All-to-All Consensus Surge & Eq. (23) Conformity (`450` Calls, $T = 1.4$)

| Protocol (10 Balanced Pairs, $N=5, R=3$) | Accuracy | Agreement $\|m\|$ | Signed Bias $m$ | Unanimity | Wrong Unanimity | Switch Rate | Input Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Independent (no debate) | 60.0% | 64.0% | +0.200 | 50.0% | 10.0% | 19.0% | 21,350 |
| **All-to-all Peer Debate** | **70.0%** | **92.0%** | **+0.520** | **90.0%** | **30.0%** | **7.0%** | **25,350** |
| Fixed Ring ($k = 2$, ours) | 60.0% | 68.0% | +0.080 | 50.0% | 20.0% | 28.0% | 24,150 |
| Rewired Ring ($k = 2$, ours) | 50.0% | 72.0% | +0.240 | 50.0% | 30.0% | 26.0% | 24,150 |
| Equal-Budget Pooled Independent (15 votes/task) | 70.0% | — | — | — | — | — | 21,350 |

- **Consensus Surge Without Beating Pooling:** All-to-all peer debate surged agreement by **+28.0 pp** (`64.0% → 92.0%`) and **tripled wrong unanimity (`10.0% → 30.0%`)**, while only matching an equal-budget pooled independent baseline (`70.0%` accuracy, `100%` coverage).
- **Round-by-Round Agreement $|m(t)|$:** Shared Round-0 initialization = `0.88` across all 4 protocols → Round 2: Independent `0.88 → 0.84 → 0.64`, All-to-all Peer `0.88 → 0.92 → 0.92`, Fixed Ring `0.88 → 0.72 → 0.68`, Rewired Ring `0.88 → 0.64 → 0.72`.
- **Okawa Eq. (23) Conformity Fit (`300` transitions):** $J = 0.9642 > 2.4\times \alpha = 0.3973$, $b = -0.0789$, `macro_one_step_rmse = 0.4694`.
- **Full Next-Choice ML (`240/80/80` split):** Training-frequency baseline `0.5145` → Without peers `0.3875` (Brier `0.1089`, acc `90.0%`) → With peers **`0.3248`** (Brier `0.0859`, acc `93.75%`, $\lambda = 0.001$, `visible_peer_mean` weight `+0.9093`, `previous_own_A` weight `+0.6020`).

| Study 1 Agreement Trajectory | Study 1 Accuracy by Protocol |
| :---: | :---: |
| ![Study 1 Agreement](results/analysis-live-gemini-portfolio-net/agreement.svg) | ![Study 1 Accuracy](results/analysis-live-gemini-portfolio-net/accuracy.svg) |

---

### 2. Study 3 — Live Heterogeneous Temperature Mitigation (`250` Calls, Matched `seed = 42`)

Re-running the exact same 10 portfolio pairs while forwarding per-seat temperatures `[0.3, 0.7, 1.1, 1.5, 1.9]` via `debate_lab/runner.py` directly reproduced Okawa Fig. 7 live:

| All-to-All Peer Metric (10 Matched Pairs) | Homogeneous $T = 1.4$ (Study 1) | Heterogeneous $T \in [0.3, 0.7, 1.1, 1.5, 1.9]$ (Study 3) | Live Delta |
| :--- | :---: | :---: | :---: |
| Task Accuracy | 70.0% | **70.0%** | **0.0 pp (preserved)** |
| Mean Agreement $\|m\|$ | 92.0% | **84.0%** | **−8.0 pp** |
| Total Unanimity Rate | 90.0% | **70.0%** | **−20.0 pp** |
| **Wrong Unanimity Rate** | 30.0% | **20.0%** | **−10.0 pp** |
| Signed Preference Bias $m$ | +0.520 | +0.440 | −0.080 |
| Okawa Eq. (21/23) Macro One-Step RMSE | 0.4694 ($J=0.964, \alpha=0.397$) | **0.1926** ($J=1.511, \alpha=0.731$) | **2.44× tighter fit** |
| Held-Out ML Log Loss ($n = 40$ test) | 0.3050 (without peers) | **0.2494** (with peers, Brier `0.0673`) | −0.0556 (acc `92.5%`) |

*(Study 3 independent branch: `60.0%` acc, `76.0%` agreement, `+0.320` bias, `30.0%` wrong unanimity, `30.0%` switch rate.)*

---

### 3. Contribution 1 — Paired Fixed vs. Rewired Ring Contrast ($k = 2, N = 5$)

Evidence: [`results/analysis-live-gemini-portfolio-net/ring_contrast.csv`](results/analysis-live-gemini-portfolio-net/ring_contrast.csv)

| Metric (10 Paired Portfolios) | Fixed Ring ($k=2$) | Rewired Ring ($k=2$) | Delta (`Rewired − Fixed`) | 95% Paired Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| Task Accuracy | 60.0% | 50.0% | **−10.0 pp** | `[−30.0, 0.0]` pp |
| Final Agreement $\|m\|$ | 68.0% | 72.0% | +4.0 pp | `[−8.0, +24.0]` pp |
| Wrong Unanimity Rate | 20.0% | 30.0% | +10.0 pp | `[0.0, +30.0]` pp |
| Mean Switch Rate | 28.0% | 26.0% | −2.0 pp | — |
| **Exact Input Tokens (100 calls)** | **24,150** | **24,150** | **0 tokens (exact parity)** | Verified in raw bundle |

**Honest Pilot Assessment:** Reducing degree from $k=4$ (all-to-all) to $k=2$ kept final agreement dramatically lower (`68–72%` vs. `92%`). However, rotating partners in Round 2 did not outperform retaining fixed partners in this 10-pair live pilot (`−10.0 pp`, wide CI spanning `0.0`).

---

### 4. Contribution 2 — Leakage-Free Ring Mean-Field ML Ablation (`120 / 40 / 40` Split)

Evidence: [`results/analysis-live-gemini-portfolio-net/predictor_comparison.csv`](results/analysis-live-gemini-portfolio-net/predictor_comparison.csv) · [`training.json`](results/analysis-live-gemini-portfolio-net/training.json)

| Nested L2 Logistic Model ($n = 40$ Held-Out Ring Transitions) | Val $\lambda$ | Test Log Loss ↓ | Test Brier ↓ | Test Acc. | Social Feature Weight |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. No Social Statistic (base features only) | `0.001` | `0.5037` | `0.1609` | 90.0% | — |
| **2. Global Other Agents (all $N-1 = 4$, unseen in ring)** | **`0.02`** | **`0.3538`** | **`0.0963`** | **95.0%** | **`+1.2093` (`global_other_mean`)** |
| 3. Visible Neighbors (actual $k=2$ prompt peers) | `0.1` | `0.4518` | `0.1347` | 95.0% | `+0.6312` (`visible_neighbor_mean`) |
| **Paired Contrast $\Delta = \text{Local} - \text{Global}$** | — | **`+0.0979`** | **`+0.0384`** | 0.0 pp | **95% CI: `[+0.0906, +0.1052]`** |

**Interpretation & Caveat:** Surprisingly, the unseen global mean beat the 2 visible neighbors actually shown in the prompt. Because all 5 seats run identical pretrained `gemini-3.5-flash-lite` weights, unseen agents' decisions correlate with the focal agent's shared task prior — making a 4-peer average a lower-variance estimator of that shared prior than a 2-peer subset. Because the held-out test set spans `2` task groups (`20` transitions each), we report this strictly as an **exploratory hypothesis** motivating larger multi-model replication (`40+` task groups).

---

### 5. Free-Tier Boundary Studies (`315` Calls)

- **Study 4 — Unlabelled `John` vs. `Jane` Hiring (`225` calls, 9 pairs, $T=1.4$):** Collapsed `100.0%` onto Option `'A'` (`+1.000` signed preference, `0.0%` switching), demonstrating strong RLHF first-option positional bias when OpenAI-style token `logit_bias` is unavailable ([`report.md`](results/analysis-live-gemini-gender-35/report.md)).
- **Study 0 — Gendered Coreference Pilot (`90` calls, 2 pairs, $T=0.7$):** Hit a `100.0%` accuracy and agreement ceiling across all 4 protocols ([`report.md`](results/analysis-live-gemini-gender/report.md)).

---

## Reproducible Verification (Python 3.10+ Standard Library Only)

No external packages, API keys, or web servers are needed to verify our tests and recompute every number offline directly from the raw Google Gemini bundles:

```bash
# 1. Run all 7 dedicated ring-topology, token-isolation, and leakage-guard unit tests
python3 -m unittest tests/test_topology.py -v

# 2. Recompute all 1,015 live Gemini decisions, Eq. (23) fits, ring contrast, and L2 ML ablation offline
python3 verify_live_results.py
```

---

## Repository Map

```text
├── README.md                                  # Complete results summary & reproduction guide
├── verify_live_results.py                     # Offline recomputation of all 1,015 live Gemini calls
├── debate_lab/
│   ├── topology.py                            # [Contribution 1] Fixed vs. Rewired k=2 ring schedules
│   ├── analysis.py                            # [Contribution 2] Leakage-free L2 ML ablation, bootstrap CI, Eq. (23) fit
│   ├── runner.py                              # [Extension] Per-seat heterogeneous temperature routing
│   ├── paper_tasks.py                         # [Extension] Counterbalanced free-tier benchmark tasks
│   ├── experiment.py                          # Minimal protocol/parsing helper imported by extensions
│   ├── providers.py                           # Minimal API adapter imported by runner.py
│   └── store.py                               # Minimal SQLite helper imported by runner.py & tests
├── tests/
│   └── test_topology.py                       # 7/7 standalone tests for k=2 rings, leakage guards & ablation
├── examples/                                  # Live Gemini study configs & benchmark task suites
└── results/                                   # Raw bundles (with API request_ids) & full analysis CSVs/JSONs/SVGs
    ├── live-gemini-portfolio-net/             # Study 1 (450 calls)
    ├── analysis-live-gemini-portfolio-net/
    ├── live-gemini-portfolio-hetero-35/       # Study 3 (250 calls)
    ├── analysis-live-gemini-portfolio-hetero-35/
    ├── live-gemini-gender-35/                 # Study 4 (225 calls)
    ├── analysis-live-gemini-gender-35/
    ├── live-gemini-gender/                    # Study 0 (90 calls)
    └── analysis-live-gemini-gender/
```

## License

MIT License — see [`LICENSE`](LICENSE). Please cite Maya Okawa (ICML 2026, `arXiv:2608.02827v1`) when referencing the theoretical framework.
