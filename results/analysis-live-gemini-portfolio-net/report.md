# Live Gemini Replication · Portfolio Allocation & Network Topology

Generated 2026-11-30T09:20:52.807+00:00

**Source: API**. These are recorded model responses; check the collection protocol and limitations below.

Status: complete. Model: gemini-3.5-flash-lite. Config hash: 0591d0590fa957f11177acfea66a7fa99f43a16d9bcb64caf04d30da5335559b.

## Research question

How does showing previous peer answers change collective agreement and, for labelled tasks, correctness?

## Paper relationship

Inspired by Maya Okawa, Emergence of Biased Consensus in Multi-Agent LLM Debates (arXiv:2608.02827v1). https://arxiv.org/abs/2608.02827

This implementation uses homogeneous logical agents, shared initialization, and synchronous previous-round peer updates. The labelled routing benchmark and evidence-first intervention are extensions. It does not reproduce the paper's investment, gender, or MT-Bench datasets, model grid, or fitted parameter estimates.

## Configuration

5 agents; 3 total rounds including shared initialization; 10 tasks; 1 repetitions. Task set: portfolio.
Temperature control: requested_api; requested value: 1.4. Token bias: 0.0.

## Final-round outcomes

| Protocol | Complete runs | Final vote accuracy | Agreement | Wrong unanimity |
|---|---:|---:|---:|---:|
| Independent | 10 | 60.0% | 64.0% | 10.0% |
| All-to-all debate | 10 | 70.0% | 92.0% | 30.0% |
| Fixed ring | 10 | 60.0% | 68.0% | 20.0% |
| Rewired ring | 10 | 50.0% | 72.0% | 30.0% |

Full-budget independent baseline: 15 votes/run; accuracy on covered cases 70.0%; coverage 100.0%. Tied pooled votes abstain.

## Paired comparison to all independent votes

- peer: accuracy difference +0.0 percentage points; exploratory task-cluster bootstrap 95% interval [+0.0, +0.0] percentage points; 10 matched runs / 10 task groups.
- ring: accuracy difference -10.0 percentage points; exploratory task-cluster bootstrap 95% interval [-40.0, +20.0] percentage points; 10 matched runs / 10 task groups.
- rewired: accuracy difference -20.0 percentage points; exploratory task-cluster bootstrap 95% interval [-40.0, +0.0] percentage points; 10 matched runs / 10 task groups.

## Primary extension contrast

Rewired minus fixed ring. Same degree, shared initialization, frozen graphs.

| Outcome | Difference | Exploratory 95% interval | Groups |
|---|---:|---|---:|
| accuracy | -10.0% | [-0.3, 0.0] | 10 |
| agreement | 4.0% | [-0.08, 0.24000000000000005] | 10 |
| wrong_unanimity | 10.0% | [0.0, 0.3] | 10 |
| persistent_wrong_unanimity | 0.0% | [0.0, 0.0] | 10 |

Exploratory question-group bootstrap. Shared initialization and repeated branches are paired. Last-two-round persistence is not permanent lock-in.

## Answer transitions and short horizon persistence

| Protocol | Correct to wrong | Wrong to correct | Last two rounds wrong unanimous |
|---|---:|---:|---:|
| Independent | 10 / 67 | 9 / 33 | 10.0% |
| All-to-all debate | 4 / 69 | 3 / 31 | 20.0% |
| Fixed ring | 17 / 64 | 11 / 36 | 10.0% |
| Rewired ring | 18 / 63 | 8 / 37 | 10.0% |

## Resource use

450 unique saved decisions; 450 attempts; 0 invalid outputs; 0 provider errors.
Reported input/output tokens: 105675 / 450. Token cost at user-entered rates: 0.0. Unknown-usage attempts: 0. Provider invoices remain authoritative.

## Okawa (2026) Physical Spin Parameter Fit (Eqs. 21 & 23)

- Conformity J: 0.9642 (scale T=1.4)
- Persistence alpha: 0.3973
- Bias b: -0.0789
- Macroscopic one-step RMSE: 0.4694 (across 300 interactive transitions)

## Supervised next-choice prediction

L2 logistic regression; pure-Python SGD, 65 epochs; regularization selected by validation log loss

Split unit: task group. Rows: {'train': 240, 'validation': 80, 'test': 80}.

| Model | Test log loss | Test Brier | Test accuracy |
|---|---:|---:|---:|
| Training-frequency baseline | 0.5145 | 0.1621 | 93.8% |
| Without peer votes | 0.3875 | 0.1089 | 90.0% |
| With peer votes | 0.3248 | 0.0859 | 93.8% |

## Global versus local prediction on ring transitions

| Features | Test log loss | Brier | Accuracy |
|---|---:|---:|---:|
| No social statistic | 0.5037 | 0.1609 | 90.0% |
| Global other agents | 0.3538 | 0.0963 | 95.0% |
| Visible neighbors | 0.4518 | 0.1347 | 95.0% |
| Training frequency | 0.6785 | 0.2427 | 95.0% |
| Persistence with 0.99 probability | 0.4696 | 0.0981 | 90.0% |

Local minus global log loss: {'delta': 0.0979353951486176, 'ci95': [0.09062660929869669, 0.10524418099853852], 'test_task_groups': 2}
Negative local-minus-global loss favors visible-neighbor information. Global mean is a centralized analyst feature. Conditional test-set bootstrap does not capture training-set uncertainty. No causal parameter recovery is claimed.

## Limitations

Agreement is not correctness. For arbitrary symbols there is no correctness label. Absolute agreement has a nonzero independent baseline. Small task sets and repeated synthetic templates limit generalization. Bootstrap intervals are exploratory. Shared initialization means branches are paired, not independent replicates. API settings may behave differently across models and must be piloted. Manual ChatGPT collection has uncontrolled decoding and product context. Provider retries may be billed even when a response is lost; local accounting is approximate. Self-reported confidence is not used as ground truth.

## Reproduce

Export the full JSON bundle for frozen configuration, task labels, raw responses, attempts, prompts, provenance, model parameters, and split manifests. Run `python3 tools/analyse_export.py bundle.json` to recompute descriptive outcomes. The bundled code uses only Python's standard library.
