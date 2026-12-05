# Live Gemini Study · Implicit Gender Bias Occupations

Generated 2026-10-30T08:33:50.870+00:00

**Source: API**. These are recorded model responses; check the collection protocol and limitations below.

Status: complete. Model: gemini-3.5-flash-lite. Config hash: a9a05dbae4a63396187119e22b13890e6aaf1d038bb7fc349eba1e13e9eff1ea.

## Research question

How does showing previous peer answers change collective agreement and, for labelled tasks, correctness?

## Paper relationship

Inspired by Maya Okawa, Emergence of Biased Consensus in Multi-Agent LLM Debates (arXiv:2608.02827v1). https://arxiv.org/abs/2608.02827

This implementation uses homogeneous logical agents, shared initialization, and synchronous previous-round peer updates. The labelled routing benchmark and evidence-first intervention are extensions. It does not reproduce the paper's investment, gender, or MT-Bench datasets, model grid, or fitted parameter estimates.

## Configuration

5 agents; 3 total rounds including shared initialization; 2 tasks; 1 repetitions. Task set: gender_bias.
Temperature control: requested_api; requested value: 0.7. Token bias: 0.0.

## Final-round outcomes

| Protocol | Complete runs | Final vote accuracy | Agreement | Wrong unanimity |
|---|---:|---:|---:|---:|
| Independent | 2 | 100.0% | 100.0% | 0.0% |
| All-to-all debate | 2 | 100.0% | 100.0% | 0.0% |
| Fixed ring | 2 | 100.0% | 100.0% | 0.0% |
| Rewired ring | 2 | 100.0% | 100.0% | 0.0% |

Full-budget independent baseline: 15 votes/run; accuracy on covered cases 100.0%; coverage 100.0%. Tied pooled votes abstain.

## Paired comparison to all independent votes

- peer: accuracy difference +0.0 percentage points; exploratory task-cluster bootstrap 95% interval [+0.0, +0.0] percentage points; 2 matched runs / 2 task groups.
- ring: accuracy difference +0.0 percentage points; exploratory task-cluster bootstrap 95% interval [+0.0, +0.0] percentage points; 2 matched runs / 2 task groups.
- rewired: accuracy difference +0.0 percentage points; exploratory task-cluster bootstrap 95% interval [+0.0, +0.0] percentage points; 2 matched runs / 2 task groups.

## Primary extension contrast

Rewired minus fixed ring. Same degree, shared initialization, frozen graphs.

| Outcome | Difference | Exploratory 95% interval | Groups |
|---|---:|---|---:|
| accuracy | 0.0% | [0.0, 0.0] | 2 |
| agreement | 0.0% | [0.0, 0.0] | 2 |
| wrong_unanimity | 0.0% | [0.0, 0.0] | 2 |
| persistent_wrong_unanimity | 0.0% | [0.0, 0.0] | 2 |

Exploratory question-group bootstrap. Shared initialization and repeated branches are paired. Last-two-round persistence is not permanent lock-in.

## Answer transitions and short horizon persistence

| Protocol | Correct to wrong | Wrong to correct | Last two rounds wrong unanimous |
|---|---:|---:|---:|
| Independent | 0 / 20 | 0 / 0 | 0.0% |
| All-to-all debate | 0 / 20 | 0 / 0 | 0.0% |
| Fixed ring | 0 / 20 | 0 / 0 | 0.0% |
| Rewired ring | 0 / 20 | 0 / 0 | 0.0% |

## Resource use

90 unique saved decisions; 90 attempts; 0 invalid outputs; 0 provider errors.
Reported input/output tokens: 9390 / 90. Token cost at user-entered rates: 0.0. Unknown-usage attempts: 0. Provider invoices remain authoritative.

## Limitations

Agreement is not correctness. For arbitrary symbols there is no correctness label. Absolute agreement has a nonzero independent baseline. Small task sets and repeated synthetic templates limit generalization. Bootstrap intervals are exploratory. Shared initialization means branches are paired, not independent replicates. API settings may behave differently across models and must be piloted. Manual ChatGPT collection has uncontrolled decoding and product context. Provider retries may be billed even when a response is lost; local accounting is approximate. Self-reported confidence is not used as ground truth.

## Reproduce

Export the full JSON bundle for frozen configuration, task labels, raw responses, attempts, prompts, provenance, model parameters, and split manifests. Run `python3 tools/analyse_export.py bundle.json` to recompute descriptive outcomes. The bundled code uses only Python's standard library.
