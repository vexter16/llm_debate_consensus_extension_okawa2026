"""Run-level analysis, paired task bootstrap, and a transparent logistic baseline.

The supervised learner is L2-regularized logistic regression trained by stochastic
gradient descent, implemented in pure Python so the app needs no package install.
All transformations and fitting use training tasks only. Metrics use held-out tasks.
"""
import math
import random
from collections import defaultdict
from .experiment import PROTOCOLS, decision_id, stable_seed
from .topology import edges_for


def average(xs):
    return sum(xs)/len(xs) if xs else None


def vote(choices):
    delta = sum(1 if x == "A" else -1 for x in choices)
    return "A" if delta > 0 else ("B" if delta < 0 else None)


def trajectories(exp):
    c = exp["config"]
    index = {r["decision_id"]: r for r in exp["decisions"]}
    runs = []
    for task in exp["tasks"]:
        for rep in range(c["repetitions"]):
            for protocol in c["protocols"]:
                rounds = []
                for t in range(c["rounds"]):
                    label = "initial" if t == 0 else protocol
                    rows = [index.get(decision_id(task["id"], rep, label, t, a)) for a in range(c["agents"])]
                    if not all(rows):
                        break
                    choices = [r["choice"] for r in rows]
                    m = sum(1 if x == "A" else -1 for x in choices)/c["agents"]
                    rounds.append({"round": t, "choices": choices, "mean": m, "agreement": abs(m), "vote": vote(choices), "correct": vote(choices) == task["answer"] if task["answer"] else None, "unanimous": abs(m) == 1, "network_edges": edges_for(c, task['id'], rep, protocol, t)})
                runs.append({"task_id": task["id"], "group": task["group"], "repetition": rep, "protocol": protocol, "answer": task["answer"], "rounds": rounds, "complete": len(rounds) == c["rounds"]})
    return runs


def bootstrap(groups, seed=42, repetitions=800):
    if len(groups) < 2:
        return None
    rng = random.Random(seed)
    values = list(groups.values())
    samples = []
    for _ in range(repetitions):
        picked = [rng.choice(values) for _ in values]
        samples.append(sum(sum(g) for g in picked)/sum(len(g) for g in picked))
    samples.sort()
    return [samples[int(.025*repetitions)], samples[min(repetitions-1, int(.975*repetitions))]]


def results(exp):
    c = exp["config"]
    runs = trajectories(exp)
    summaries, series = [], []
    for protocol in c["protocols"]:
        selected = [r for r in runs if r["protocol"] == protocol]
        finals = [r["rounds"][-1] for r in selected if r["complete"]]
        labelled = [r for r in finals if r["correct"] is not None]
        switches = []
        harmful, beneficial, correct_opportunities, wrong_opportunities = 0, 0, 0, 0
        for run in selected:
            for old, new in zip(run["rounds"], run["rounds"][1:]):
                switches.extend(a != b for a, b in zip(old["choices"], new["choices"]))
                if run['answer']:
                    for a,b in zip(old['choices'], new['choices']):
                        correct_opportunities += a == run['answer']; wrong_opportunities += a != run['answer']
                        harmful += a == run['answer'] and b != run['answer']
                        beneficial += a != run['answer'] and b == run['answer']
        persistent = [all(x['unanimous'] and x['correct'] is False for x in r['rounds'][-2:]) for r in selected if r['complete'] and r['answer']]
        summaries.append({"protocol": protocol, "label": PROTOCOLS[protocol], "complete_runs": len(finals), "accuracy": average([r["correct"] for r in labelled]), "agreement": average([r["agreement"] for r in finals]), "signed_preference": average([r["mean"] for r in finals]), "unanimity": average([r["unanimous"] for r in finals]), "wrong_unanimity": average([r["unanimous"] and not r["correct"] for r in labelled]), "switch_rate": average(switches), "persistent_wrong_unanimity": average(persistent), "correct_to_wrong": harmful, "wrong_to_correct": beneficial, "correct_opportunities": correct_opportunities, "wrong_opportunities": wrong_opportunities, "correct_to_wrong_rate": harmful/correct_opportunities if correct_opportunities else None, "wrong_to_correct_rate": beneficial/wrong_opportunities if wrong_opportunities else None})
        for t in range(c["rounds"]):
            points = [r["rounds"][t] for r in selected if len(r["rounds"]) > t]
            series.append({"protocol": protocol, "round": t, "n": len(points), "agreement": average([r["agreement"] for r in points]), "signed_preference": average([r["mean"] for r in points]), "accuracy": average([r["correct"] for r in points if r["correct"] is not None])})
    full_budget = {}
    for run in runs:
        if run["protocol"] == "independent" and run["complete"]:
            pooled = [x for t in run["rounds"] for x in t["choices"]]
            prediction = vote(pooled)
            full_budget[(run["task_id"], run["repetition"])] = {"vote": prediction, "correct": prediction == run["answer"] if run["answer"] else None, "covered": prediction is not None}
    comparisons = []
    for protocol in c["protocols"]:
        if protocol == "independent":
            continue
        groups = defaultdict(list)
        n = 0
        for run in runs:
            baseline = full_budget.get((run["task_id"], run["repetition"]))
            if run["protocol"] == protocol and run["complete"] and run["answer"] and baseline and baseline["covered"]:
                groups[run["group"]].append(int(run["rounds"][-1]["correct"])-int(baseline["correct"]))
                n += 1
        comparisons.append({"protocol": protocol, "paired_runs": n, "task_groups": len(groups), "accuracy_delta": average([x for values in groups.values() for x in values]), "ci95": bootstrap(groups, c["seed"]), "baseline": f"all {c['agents']*c['rounds']} independent votes", "tie_policy": "Independent pooled ties abstain and are excluded from paired accuracy; coverage is reported."})
    attempts = exp["attempts"]
    known_cost = [r["cost_usd"] for r in attempts if r.get("cost_usd") is not None]
    covered = [r for r in full_budget.values() if r["covered"] and r["correct"] is not None]
    n_agents = c["agents"]
    fair_agreement = sum(math.comb(n_agents, k)*abs((2*k-n_agents)/n_agents) for k in range(n_agents+1))/2**n_agents
    return {"source": c["mode"], "partial": exp["status"] != "complete", "protocols": summaries, "series": series, "comparisons": comparisons, "ring_contrast": ring_contrast(runs, c), "okawa_fit": okawa_diagnostic_fit(exp, runs), "full_budget_baseline": {"complete_runs": len(full_budget), "coverage": average([x["covered"] for x in full_budget.values()]), "accuracy_on_covered": average([x["correct"] for x in covered]), "votes_per_run": c["agents"]*c["rounds"]}, "resources": {"saved_decisions": len(exp["decisions"]), "attempts": len(attempts), "invalid_answers": sum(a["status"] == "invalid" for a in attempts), "provider_errors": sum(a["status"] == "error" for a in attempts), "input_tokens": sum(a.get("input_tokens") or 0 for a in attempts), "output_tokens": sum(a.get("output_tokens") or 0 for a in attempts), "reported_token_cost_usd": sum(known_cost) if known_cost else None, "usage_unknown_attempts": sum(bool(a.get("usage_unknown")) for a in attempts), "budget_accounted_usd": sum(a.get("budget_charge_usd", 0) for a in attempts), "by_branch": branch_resources(attempts)}, "fair_independent_expected_agreement": fair_agreement, "runs": runs, "training": exp["training"]}


def okawa_diagnostic_fit(exp, runs=None):
    """Estimate effective spin conformity J, alignment alpha, and bias b per Okawa (2026) Eqs. 21 & 23."""
    c = exp["config"]
    T = float(c.get("temperature", 1.0)) if c.get("send_temperature", True) else 1.0
    rows = []
    for r in exp["decisions"]:
        if r.get("round", 0) == 0 or r.get("peer_fraction") is None:
            continue
        m_peer = 2.0 * r["peer_fraction"] - 1.0
        g_own = 1.0 if r.get("previous_own") == "A" else -1.0
        y = 1.0 if r.get("choice") == "A" else 0.0
        rows.append((1.0, m_peer, g_own, y))
    if len(rows) < 10:
        return None
    w = [0.0, 0.0, 0.0]
    rng = random.Random(c.get("seed", 42))
    idx = list(range(len(rows)))
    for epoch in range(80):
        rng.shuffle(idx)
        lr = 0.08 / (1.0 + 0.05 * epoch)
        for i in idx:
            x0, x1, x2, y = rows[i]
            p = sigmoid(w[0] * x0 + w[1] * x1 + w[2] * x2)
            err = p - y
            w[0] -= lr * (err * x0 + 1e-4 * w[0])
            w[1] -= lr * (err * x1 + 1e-4 * w[1])
            w[2] -= lr * (err * x2 + 1e-4 * w[2])
    scale = 0.5 * T
    j_eff = scale * w[1]
    alpha_eff = scale * w[2]
    b_eff = scale * w[0]
    # Macroscopic step error (Eq. 21): m(t+1) vs tanh((w1*m(t) + w2*m(t) + w0)/2)
    macro_sq_errs = []
    if runs:
        for run in runs:
            if run["protocol"] == "independent" or len(run["rounds"]) < 2:
                continue
            for prev_r, next_r in zip(run["rounds"], run["rounds"][1:]):
                m_t = prev_r["mean"]
                m_hat = math.tanh(0.5 * (w[1] * m_t + w[2] * m_t + w[0]))
                macro_sq_errs.append((next_r["mean"] - m_hat) ** 2)
    rmse = math.sqrt(sum(macro_sq_errs) / len(macro_sq_errs)) if macro_sq_errs else None
    return {
        "n_transitions": len(rows),
        "temperature_used": T,
        "conformity_J": round(j_eff, 4),
        "persistence_alpha": round(alpha_eff, 4),
        "bias_b": round(b_eff, 4),
        "macro_one_step_rmse": round(rmse, 4) if rmse is not None else None,
        "formula": "P(sigma=+1) = sigmoid(2/T * (J*m_peer + alpha*g_own + b)) [Okawa Eq. 23]",
    }


def branch_resources(attempts):
    out = {}
    for a in attempts:
        row = out.setdefault(a.get('protocol','unknown'), {'attempts':0, 'input_tokens':0, 'output_tokens':0, 'known_usage_attempts':0, 'latency_ms':0, 'reported_cost_usd':0})
        row['attempts'] += 1
        for field in ('input_tokens','output_tokens','latency_ms'):
            row[field] += a.get(field) or 0
        row['known_usage_attempts'] += a.get('input_tokens') is not None and a.get('output_tokens') is not None
        row['reported_cost_usd'] += a.get('cost_usd') or 0
    return out


def ring_contrast(runs, config):
    if not {'ring','rewired'} <= set(config['protocols']):
        return None
    fixed = {(r['task_id'],r['repetition']):r for r in runs if r['protocol']=='ring' and r['complete']}
    groups = {key:defaultdict(list) for key in ('accuracy','agreement','wrong_unanimity','persistent_wrong_unanimity')}
    n = 0
    for r in runs:
        f = fixed.get((r['task_id'],r['repetition']))
        if r['protocol'] != 'rewired' or not r['complete'] or not f:
            continue
        n += 1
        a,b = f['rounds'][-1],r['rounds'][-1]
        groups['agreement'][r['group']].append(b['agreement']-a['agreement'])
        if r['answer']:
            groups['accuracy'][r['group']].append(int(b['correct'])-int(a['correct']))
            groups['wrong_unanimity'][r['group']].append(int(b['unanimous'] and not b['correct'])-int(a['unanimous'] and not a['correct']))
            event = lambda x: all(y['unanimous'] and y['correct'] is False for y in x['rounds'][-2:])
            groups['persistent_wrong_unanimity'][r['group']].append(int(event(r))-int(event(f)))
    return {'direction':'rewired minus fixed ring', 'paired_runs':n, 'outcomes':{key:{'delta':average([v for vs in g.values() for v in vs]), 'ci95':bootstrap(g, config['seed']), 'task_groups':len(g)} for key,g in groups.items()}, 'warning':'Exploratory question-group bootstrap. Shared initialization and repeated branches are paired. Last-two-round persistence is not permanent lock-in.'}


def prediction_rows(exp):
    tasks = {t["id"]: t for t in exp["tasks"]}
    c = exp["config"]
    rows = []
    names = ["previous_own_A", "round_fraction", "A_presented_first", "verification_prompt", "peers_visible", "requested_temperature", "injected_token_bias", "visible_peer_mean"]
    for r in exp["decisions"]:
        if r["round"] == 0:
            continue
        task = tasks[r["task_id"]]
        group = task["group"] if c["study"] != "symbols" else f"{task['id']}:rep{r['repetition']}"
        peer = 0 if r["peer_fraction"] is None else 2*r["peer_fraction"]-1
        x = [int(r["previous_own"] == "A"), r["round"]/(c["rounds"]-1), int(r["option_order"][0] == "A"), int(r["protocol"] == "verify"), int(r["peer_fraction"] is not None), r.get("requested_temperature", c["temperature"]) if c["send_temperature"] else 0, r.get("requested_bias", c["bias"]), peer]
        rows.append({"x": x, "y": int(r["choice"] == "A"), "group": group, "decision_id": r["decision_id"], "previous": int(r["previous_own"] == "A")})
    return rows, names


def sigmoid(x):
    return 1/(1+math.exp(-max(-35, min(35, x))))


def probability_metrics(y, probabilities):
    if not y:
        return None
    ps = [min(1-1e-7, max(1e-7, p)) for p in probabilities]
    return {"n": len(y), "accuracy": average([int(p >= .5) == target for p, target in zip(ps, y)]), "log_loss": -average([target*math.log(p)+(1-target)*math.log(1-p) for p, target in zip(ps, y)]), "brier": average([(p-target)**2 for p, target in zip(ps, y)])}


def fit_logistic(rows, dimensions, regularization, seed=42):
    means = [average([r["x"][j] for r in rows]) for j in range(dimensions)]
    scales = [max(1e-9, math.sqrt(average([(r["x"][j]-means[j])**2 for r in rows]))) for j in range(dimensions)]
    features = [[1]+[(r["x"][j]-means[j])/scales[j] for j in range(dimensions)] for r in rows]
    weights = [0.]*(dimensions+1)
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    for epoch in range(65):
        rng.shuffle(indices)
        rate = .065/(1+.06*epoch)
        for i in indices:
            x = features[i]
            delta = sigmoid(sum(w*v for w, v in zip(weights, x)))-rows[i]["y"]
            weights[0] -= rate*delta
            for j in range(1, len(weights)):
                weights[j] -= rate*(delta*x[j]+regularization*weights[j])
    return {"weights": weights, "means": means, "scales": scales, "regularization": regularization}


def predict(model, rows):
    return [sigmoid(model["weights"][0]+sum(w*(r["x"][j]-m)/s for j, (w,m,s) in enumerate(zip(model["weights"][1:], model["means"], model["scales"])))) for r in rows]


def train_predictor(exp):
    if exp["status"] != "complete":
        raise ValueError("Complete collection before training, so subsequent observations cannot alter a held-out evaluation.")
    rows, names = prediction_rows(exp)
    groups = sorted(set(r["group"] for r in rows))
    if len(groups) < 10 or len(rows) < 60:
        raise ValueError(f"Need at least 10 independent task/run groups and 60 transitions. This study has {len(groups)} groups and {len(rows)} transitions. Create a larger study or use descriptive results.")
    rng = random.Random(exp["config"]["seed"])
    rng.shuffle(groups)
    ntrain, nval = int(len(groups)*.6), max(1, int(len(groups)*.2))
    split_groups = {"train": groups[:ntrain], "validation": groups[ntrain:ntrain+nval], "test": groups[ntrain+nval:]}
    splits = {name: [r for r in rows if r["group"] in set(g)] for name, g in split_groups.items()}
    if len({r["y"] for r in splits["train"]}) < 2:
        raise ValueError("Training tasks contain only one observed answer class. Logistic fitting is uninformative here; report this ceiling/collapse or collect a larger, predeclared study.")
    frequency = (sum(r["y"] for r in splits["train"])+1)/(len(splits["train"])+2)
    ytest = [r["y"] for r in splits["test"]]
    reports = [{"name": "Training-frequency baseline", "test": probability_metrics(ytest, [frequency]*len(ytest))}]
    models = {}
    for title, dimensions in [("Without peer votes", len(names)-1), ("With peer votes", len(names))]:
        candidates = []
        for penalty in (.001, .02, .1):
            model = fit_logistic(splits["train"], dimensions, penalty, exp["config"]["seed"])
            validation = probability_metrics([r["y"] for r in splits["validation"]], predict(model, splits["validation"]))
            candidates.append((validation["log_loss"], model, validation))
        _, model, validation = min(candidates, key=lambda x: x[0])
        ps = predict(model, splits["test"])
        reports.append({"name": title, "validation": validation, "test": probability_metrics(ytest, ps), "regularization": model["regularization"]})
        models[title] = {**model, "features": names[:dimensions]}
    persistence = average([r["previous"] == r["y"] for r in splits["test"]])
    calibration = []
    full_ps = predict(models["With peer votes"], splits["test"])
    for lo in range(5):
        indices = [i for i,p in enumerate(full_ps) if lo/5 <= p < (lo+1)/5 or (lo == 4 and p == 1)]
        if indices:
            calibration.append({"bin": f"{lo/5:.1f}–{(lo+1)/5:.1f}", "n": len(indices), "predicted": average([full_ps[i] for i in indices]), "observed": average([ytest[i] for i in indices])})
    return {"source": exp["config"]["mode"], "target": "Next agent choice is A (not task correctness)", "method": "L2 logistic regression; pure-Python SGD, 65 epochs; regularization selected by validation log loss", "split_unit": "task group" if exp["config"]["study"] != "symbols" else "matched run family", "split_groups": split_groups, "split_decisions": {name: [r["decision_id"] for r in rs] for name,rs in splits.items()}, "rows": {name: len(rs) for name,rs in splits.items()}, "reports": reports, "persistence_accuracy": persistence, "models": models, "calibration": calibration, "topology_ablation": topology_ablation(exp, split_groups), "warning": "Predictive coefficients describe observed choice behavior, not causal conformity or a guarantee of correctness. Small held-out sets have substantial uncertainty."}


def topology_ablation(exp, split_groups):
    """Same rows and split for no-social, global, and local predictors."""
    if not {'ring','rewired'} <= set(exp['config']['protocols']):
        return None
    c=exp['config']; tasks={t['id']:t for t in exp['tasks']}
    rows=[]
    for r in exp['decisions']:
        if r['protocol'] not in ('ring','rewired') or r['round']==0:
            continue
        group=tasks[r['task_id']]['group'] if c['study']!='symbols' else f"{r['task_id']}:rep{r['repetition']}"
        rows.append({'x':[int(r['previous_own']=='A'), r['round']/(c['rounds']-1), int(r['option_order'][0]=='A'), r['global_other_mean'], 2*r['peer_fraction']-1], 'y':int(r['choice']=='A'), 'group':group, 'decision_id':r['decision_id']})
    splits={s:[r for r in rows if r['group'] in set(gs)] for s,gs in split_groups.items()}
    if any(not r for r in splits.values()) or len({r['y'] for r in splits['train']})<2:
        return {'status':'unavailable', 'reason':'Insufficient ring data or answer classes in the fixed split.'}
    names=['previous_own_A','round_fraction','A_presented_first','global_other_mean','visible_neighbor_mean']
    reports=[]; models={}; predictions={}
    for title, cols in [('No social statistic',[0,1,2]),('Global other agents',[0,1,2,3]),('Visible neighbors',[0,1,2,4])]:
        selected={s:[{**r,'x':[r['x'][j] for j in cols]} for r in rs] for s,rs in splits.items()}
        candidates=[]
        for penalty in (.001,.02,.1):
            model=fit_logistic(selected['train'],len(cols),penalty,c['seed'])
            val=probability_metrics([r['y'] for r in selected['validation']],predict(model,selected['validation']))
            candidates.append((val['log_loss'],model,val))
        _,model,val=min(candidates,key=lambda x:x[0])
        ps=predict(model,selected['test']);predictions[title]=ps
        reports.append({'name':title,'validation':val,'test':probability_metrics([r['y'] for r in splits['test']],ps),'regularization':model['regularization']})
        models[title]={**model,'features':[names[j] for j in cols]}
    freq=(sum(r['y'] for r in splits['train'])+1)/(len(splits['train'])+2)
    baselines=[{'name':'Training frequency','test':probability_metrics([r['y'] for r in splits['test']],[freq]*len(splits['test']))}, {'name':'Persistence with 0.99 probability','test':probability_metrics([r['y'] for r in splits['test']],[.99 if r['x'][0] else .01 for r in splits['test']])}]
    diffs=defaultdict(list)
    for r,local,glob in zip(splits['test'],predictions['Visible neighbors'],predictions['Global other agents']):
        def loss(p):
            p=max(1e-9,min(1-1e-9,p));return -(r['y']*math.log(p)+(1-r['y'])*math.log(1-p))
        diffs[r['group']].append(loss(local)-loss(glob))
    return {'status':'complete','target':'Next answer is A, only fixed and rewired ring transitions', 'rows':{s:len(rs) for s,rs in splits.items()}, 'split_groups':split_groups, 'split_decisions':{s:[r['decision_id'] for r in rs] for s,rs in splits.items()}, 'reports':reports,'baselines':baselines,'models':models,'local_minus_global_log_loss':{'delta':average([x for xs in diffs.values() for x in xs]),'ci95':bootstrap(diffs,c['seed']),'test_task_groups':len(diffs)}, 'note':'Negative local-minus-global loss favors visible-neighbor information. Global mean is a centralized analyst feature. Conditional test-set bootstrap does not capture training-set uncertainty. No causal parameter recovery is claimed.'}
