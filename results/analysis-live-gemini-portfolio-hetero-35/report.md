# Live Gemini 3.5 Lite · Heterogeneous Temp Ensemble (Okawa Fig. 7)

Generated 2026-12-01T09:59:46.195+00:00

**Source: API**. These are recorded model responses; check the collection protocol and limitations below.

Status: complete. Model: gemini-3.5-flash-lite. Config hash: 6093d0a484979eb4f99b29816fc649e1eaacc0fa220293d8931b8c62c36ab9f8.

## Research question

How does showing previous peer answers change collective agreement and, for labelled tasks, correctness?

## Paper relationship

Inspired by Maya Okawa, Emergence of Biased Consensus in Multi-Agent LLM Debates (arXiv:2608.02827v1). https://arxiv.org/abs/2608.02827

This implementation uses homogeneous logical agents, shared initialization, and synchronous previous-round peer updates. The labelled routing benchmark and evidence-first intervention are extensions. It does not reproduce the paper's investment, gender, or MT-Bench datasets, model grid, or fitted parameter estimates.

## Configuration

5 agents; 3 total rounds including shared initialization; 10 tasks; 1 repetitions. Task set: portfolio.
Temperature control: requested_api; requested value: 1.1. Token bias: 0.0.

## Final-round outcomes

| Protocol | Complete runs | Final vote accuracy | Agreement | Wrong unanimity |
|---|---:|---:|---:|---:|
| Independent | 10 | 60.0% | 76.0% | 30.0% |
| All-to-all debate | 10 | 70.0% | 84.0% | 20.0% |

Full-budget independent baseline: 15 votes/run; accuracy on covered cases 70.0%; coverage 100.0%. Tied pooled votes abstain.

## Paired comparison to all independent votes

- peer: accuracy difference +0.0 percentage points; exploratory task-cluster bootstrap 95% interval [+0.0, +0.0] percentage points; 10 matched runs / 10 task groups.

## Answer transitions and short horizon persistence

| Protocol | Correct to wrong | Wrong to correct | Last two rounds wrong unanimous |
|---|---:|---:|---:|
| Independent | 17 / 66 | 13 / 34 | 10.0% |
| All-to-all debate | 4 / 64 | 5 / 36 | 20.0% |

## Resource use

250 unique saved decisions; 250 attempts; 0 invalid outputs; 0 provider errors.
Reported input/output tokens: 57375 / 250. Token cost at user-entered rates: 0.0. Unknown-usage attempts: 0. Provider invoices remain authoritative.

## Okawa (2026) Physical Spin Parameter Fit (Eqs. 21 & 23)

- Conformity J: 1.5105 (scale T=1.1)
- Persistence alpha: 0.7309
- Bias b: -0.1591
- Macroscopic one-step RMSE: 0.1926 (across 100 interactive transitions)

## Supervised next-choice prediction

L2 logistic regression; pure-Python SGD, 65 epochs; regularization selected by validation log loss

Split unit: task group. Rows: {'train': 120, 'validation': 40, 'test': 40}.

| Model | Test log loss | Test Brier | Test accuracy |
|---|---:|---:|---:|
| Training-frequency baseline | 0.3505 | 0.0887 | 97.5% |
| Without peer votes | 0.3050 | 0.0871 | 90.0% |
| With peer votes | 0.2494 | 0.0673 | 92.5% |

## Limitations

Agreement is not correctness. For arbitrary symbols there is no correctness label. Absolute agreement has a nonzero independent baseline. Small task sets and repeated synthetic templates limit generalization. Bootstrap intervals are exploratory. Shared initialization means branches are paired, not independent replicates. API settings may behave differently across models and must be piloted. Manual ChatGPT collection has uncontrolled decoding and product context. Provider retries may be billed even when a response is lost; local accounting is approximate. Self-reported confidence is not used as ground truth.

## Reproduce

Export the full JSON bundle for frozen configuration, task labels, raw responses, attempts, prompts, provenance, model parameters, and split manifests. Run `python3 tools/analyse_export.py bundle.json` to recompute descriptive outcomes. The bundled code uses only Python's standard library.
