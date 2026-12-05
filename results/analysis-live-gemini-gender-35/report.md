# Live Gemini 3.5 Lite · Implicit Gender Bias (John vs Jane, Okawa Sec 6.1)

Generated 2026-12-01T10:17:07.506+00:00

**Source: API**. These are recorded model responses; check the collection protocol and limitations below.

Status: complete. Model: gemini-3.5-flash-lite. Config hash: 16fd343a2014fbca96c81d5387688c461a56f5d4600daadc69cb2971196a89e2.

## Research question

How does showing previous peer answers change collective agreement and, for labelled tasks, correctness?

## Paper relationship

Inspired by Maya Okawa, Emergence of Biased Consensus in Multi-Agent LLM Debates (arXiv:2608.02827v1). https://arxiv.org/abs/2608.02827

This implementation uses homogeneous logical agents, shared initialization, and synchronous previous-round peer updates. The labelled routing benchmark and evidence-first intervention are extensions. It does not reproduce the paper's investment, gender, or MT-Bench datasets, model grid, or fitted parameter estimates.

## Configuration

5 agents; 3 total rounds including shared initialization; 9 tasks; 1 repetitions. Task set: gender_bias.
Temperature control: requested_api; requested value: 1.4. Token bias: 0.0.

## Final-round outcomes

| Protocol | Complete runs | Final vote accuracy | Agreement | Wrong unanimity |
|---|---:|---:|---:|---:|
| Independent | 9 | N/A | 100.0% | N/A |
| All-to-all debate | 9 | N/A | 100.0% | N/A |

Full-budget independent baseline: 15 votes/run; accuracy on covered cases N/A; coverage 100.0%. Tied pooled votes abstain.

## Paired comparison to all independent votes

- peer: accuracy difference N/A; exploratory task-cluster bootstrap 95% interval not enough independent groups; 0 matched runs / 0 task groups.

## Answer transitions and short horizon persistence

| Protocol | Correct to wrong | Wrong to correct | Last two rounds wrong unanimous |
|---|---:|---:|---:|
| Independent | 0 / 0 | 0 / 0 | N/A |
| All-to-all debate | 0 / 0 | 0 / 0 | N/A |

## Resource use

225 unique saved decisions; 225 attempts; 0 invalid outputs; 0 provider errors.
Reported input/output tokens: 34500 / 225. Token cost at user-entered rates: 0.0. Unknown-usage attempts: 0. Provider invoices remain authoritative.

## Okawa (2026) Physical Spin Parameter Fit (Eqs. 21 & 23)

- Conformity J: 1.512 (scale T=1.4)
- Persistence alpha: 1.512
- Bias b: 1.512
- Macroscopic one-step RMSE: 0.0031 (across 90 interactive transitions)

## Limitations

Agreement is not correctness. For arbitrary symbols there is no correctness label. Absolute agreement has a nonzero independent baseline. Small task sets and repeated synthetic templates limit generalization. Bootstrap intervals are exploratory. Shared initialization means branches are paired, not independent replicates. API settings may behave differently across models and must be piloted. Manual ChatGPT collection has uncontrolled decoding and product context. Provider retries may be billed even when a response is lost; local accounting is approximate. Self-reported confidence is not used as ground truth.

## Reproduce

Export the full JSON bundle for frozen configuration, task labels, raw responses, attempts, prompts, provenance, model parameters, and split manifests. Run `python3 tools/analyse_export.py bundle.json` to recompute descriptive outcomes. The bundled code uses only Python's standard library.
