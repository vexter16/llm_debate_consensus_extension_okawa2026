"""Validated study configuration, labelled tasks, and synchronous prompt construction.

No provider SDKs or network access live in this module. A logical decision has a
stable ID; protocol branches share initialization, never current-round answers.
"""
import hashlib
import json
import math
import random
import re
from .topology import build_schedules, edges_for, neighbors, branch_order

PROTOCOLS = {"independent": "Independent", "peer": "All-to-all debate", "verify": "Verification prompt", "ring": "Fixed ring", "rewired": "Rewired ring"}
PROVIDERS = {
    "gemini": {"label": "Google Gemini", "kind": "gemini", "url": "https://generativelanguage.googleapis.com/v1beta", "env": "GEMINI_API_KEY", "bias": False, "model": ""},
    "groq": {"label": "Groq", "kind": "chat", "url": "https://api.groq.com/openai/v1", "env": "GROQ_API_KEY", "bias": False, "model": ""},
    "openai": {"label": "OpenAI", "kind": "chat", "url": "https://api.openai.com/v1", "env": "OPENAI_API_KEY", "bias": True, "model": ""},
    "openrouter": {"label": "OpenRouter", "kind": "chat", "url": "https://openrouter.ai/api/v1", "env": "OPENROUTER_API_KEY", "bias": False, "model": ""},
    "together": {"label": "Together AI", "kind": "chat", "url": "https://api.together.xyz/v1", "env": "TOGETHER_API_KEY", "bias": True, "model": ""},
    "fireworks": {"label": "Fireworks AI", "kind": "chat", "url": "https://api.fireworks.ai/inference/v1", "env": "FIREWORKS_API_KEY", "bias": True, "model": ""},
    "anthropic": {"label": "Anthropic", "kind": "anthropic", "url": "https://api.anthropic.com/v1", "env": "ANTHROPIC_API_KEY", "bias": False, "model": ""},
    "custom": {"label": "Custom / local chat endpoint", "kind": "chat", "url": "http://127.0.0.1:8000/v1", "env": "LLM_API_KEY", "bias": False, "model": ""},
}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def stable_seed(*parts):
    return int(hashlib.sha256(canonical(parts).encode()).hexdigest()[:14], 16)


def number(value, name, lo, hi, integer=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number.")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.") from None
    if not math.isfinite(result) or not lo <= result <= hi or (integer and result != int(result)):
        raise ValueError(f"{name} must be {'an integer' if integer else 'a number'} between {lo} and {hi}.")
    return int(result) if integer else result


def boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, not a string or number.")
    return value


STUDIES = ("routing", "symbols", "custom", "gender_bias", "portfolio", "llm_judge")


def validate_config(data, simulation=False):
    if not isinstance(data, dict):
        raise ValueError("Configuration must be an object.")
    mode = data.get("mode", "manual")
    if mode not in (["simulation"] if simulation else ["api", "manual"]):
        raise ValueError("Choose API or manual mode.")
    study = data.get("study", "routing")
    if study not in STUDIES:
        raise ValueError("Unknown task set.")
    protocols = data.get("protocols", ["independent", "peer", "verify"])
    if not isinstance(protocols, list) or not protocols or any(p not in PROTOCOLS for p in protocols) or len(set(protocols)) != len(protocols):
        raise ValueError("Choose unique, supported protocols.")
    if "independent" not in protocols:
        raise ValueError("Include the independent baseline for a fair comparison.")
    if study in ("symbols", "gender_bias") and "verify" in protocols:
        raise ValueError("Unlabelled implicit-bias and arbitrary symbol tasks have no objective answer to verify. Use independent, peer, ring, or rewired protocols.")
    title = str(data.get("name", "Untitled experiment")).strip()
    model = str(data.get("model", "")).strip()
    if not 1 <= len(title) <= 100 or len(model) > 160:
        raise ValueError("Use a title of 1–100 characters and model label under 160 characters.")
    if mode in ("api", "manual") and not model:
        raise ValueError("Enter the API model ID or the displayed ChatGPT model label.")
    provider = data.get("provider", "gemini")
    if provider not in PROVIDERS:
        raise ValueError("Unknown provider.")
    c = {
        "name": title, "mode": mode, "study": study, "model": model or "synthetic-binary-agents-v1",
        "provider": provider, "agents": number(data.get("agents", 5), "Agent count", 3, 11, True),
        "rounds": number(data.get("rounds", 3), "Rounds", 2, 10, True),
        "task_count": number(data.get("task_count", 12), "Tasks", 1, 250, True),
        "repetitions": number(data.get("repetitions", 2), "Repetitions", 1, 30, True),
        "seed": number(data.get("seed", 42), "Seed", 0, 2147483647, True),
        "temperature": number(data.get("temperature", .8), "Temperature", .05, 2),
        "send_temperature": boolean(data.get("send_temperature", True), "Send temperature") and mode != "manual",
        "protocols": sorted(protocols, key=lambda p: list(PROTOCOLS).index(p)),
        "max_output_tokens": number(data.get("max_output_tokens", 64), "Output token cap", 4, 8192, True),
        "output_token_field": data.get("output_token_field", "max_tokens"),
        "requests_per_minute": number(data.get("requests_per_minute", 15), "Requests/minute", 1, 600),
        "request_limit": number(data.get("request_limit", 10000), "Attempt limit", 1, 50000, True),
        "input_price": number(data.get("input_price", 0), "Input price", 0, 1000),
        "output_price": number(data.get("output_price", 0), "Output price", 0, 1000),
        "budget_usd": number(data.get("budget_usd", 2), "Budget", .01, 1000),
        "free_tier": boolean(data.get("free_tier", False), "Free tier"),
        "bias": number(data.get("bias", 0), "Token bias", -10, 10),
        "bias_token_id": None,
        "disable_thinking": boolean(data.get("disable_thinking", False), "Disable thinking"),
        "notes": str(data.get("notes", ""))[:2000], "prompt_version": "binary-choice-v1",
        "simulation_coupling": number(data.get("simulation_coupling", 1.25), "Simulation coupling", 0, 3),
        "branch_order": data.get("branch_order", "fixed"),
        "heterogeneous": bool(data.get("heterogeneous", False)),
        "agent_models": data.get("agent_models") if isinstance(data.get("agent_models"), list) else None,
        "agent_temperatures": data.get("agent_temperatures") if isinstance(data.get("agent_temperatures"), list) else None,
        "agent_biases": data.get("agent_biases") if isinstance(data.get("agent_biases"), list) else None,
    }
    if c['branch_order'] not in ('fixed', 'counterbalanced'):
        raise ValueError('Choose fixed or counterbalanced branch order.')
    if any(x in protocols for x in ('ring','rewired')):
        if c['agents'] < 5:
            raise ValueError('Ring studies require at least five agents. With three agents the ring equals all-to-all.')
        c['prompt_version'] = 'binary-choice-v2-topology'
        c['topology_version'] = 'undirected-ring-schedule-v1'
    if c["agents"] % 2 == 0:
        raise ValueError("Choose an odd agent count (3, 5, 7, 9, or 11) to avoid tied final votes.")
    if c["output_token_field"] not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("Unsupported output token parameter.")
    url = str(data.get("base_url") or PROVIDERS[provider]["url"]).strip().rstrip("/")
    from urllib.parse import urlparse
    parsed = urlparse(url)
    if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
        raise ValueError("Use a base URL without credentials, query, or fragment.")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")):
        raise ValueError("API endpoints must use HTTPS; HTTP is allowed only for a local model endpoint.")
    if provider != "custom" and url != PROVIDERS[provider]["url"]:
        raise ValueError("Use Custom endpoint to configure a different base URL.")
    c["base_url"] = url
    if c["heterogeneous"]:
        n_ag = c["agents"]
        if c["agent_models"] is not None:
            if len(c["agent_models"]) != n_ag or any(not isinstance(m, str) or not 1 <= len(m.strip()) <= 160 for m in c["agent_models"]):
                raise ValueError(f"Agent model list must contain exactly {n_ag} valid model IDs.")
            c["agent_models"] = [m.strip() for m in c["agent_models"]]
        if c["agent_temperatures"] is not None:
            if len(c["agent_temperatures"]) != n_ag:
                raise ValueError(f"Agent temperature list must contain exactly {n_ag} values.")
            c["agent_temperatures"] = [number(v, f"Agent {i+1} temperature", .05, 2) for i, v in enumerate(c["agent_temperatures"])]
        if c["agent_biases"] is not None:
            if len(c["agent_biases"]) != n_ag:
                raise ValueError(f"Agent bias list must contain exactly {n_ag} values.")
            c["agent_biases"] = [number(v, f"Agent {i+1} bias", -10, 10) for i, v in enumerate(c["agent_biases"])]
    if c["bias"] or (mode == "api" and c["heterogeneous"] and c["agent_biases"] and any(b != 0 for b in c["agent_biases"])):
        if mode != "api" or not PROVIDERS[provider]["bias"]:
            raise ValueError("This mode/provider does not support the token-bias experiment. Prompt preference is a different intervention.")
        c["bias_token_id"] = number(data.get("bias_token_id"), "Verified token ID", 0, 10000000, True)
        if not data.get("bias_confirmed"):
            raise ValueError("Confirm that this token ID represents the intended A answer for the selected model/tokenizer.")
    c["temperature_control"] = 'synthetic_noise' if mode=='simulation' else ("requested_api" if c["send_temperature"] else ("uncontrolled_chatgpt" if mode == "manual" else "omitted"))
    if study == "custom":
        tasks = data.get("custom_tasks")
        if not isinstance(tasks, list) or not 1 <= len(tasks) <= 250:
            raise ValueError("Custom tasks must be a JSON array containing 1–250 tasks.")
        clean = []
        for i, task in enumerate(tasks):
            if not isinstance(task, dict) or not isinstance(task.get("prompt"), str) or not 10 <= len(task["prompt"]) <= 12000:
                raise ValueError(f"Custom task {i + 1} needs a prompt of 10–12,000 characters.")
            if task.get("answer") not in ("A", "B"):
                raise ValueError(f"Custom task {i + 1} needs answer A or B.")
            # A supplied group keeps related task variants together in the ML split.
            clean.append({"id": f"task-{i+1:03}", "prompt": task["prompt"], "answer": task["answer"], "group": str(task.get("group", f"custom-{i+1}"))[:100], "kind": "custom"})
        c["custom_tasks"] = clean
        c["task_count"] = len(clean)
    total = c["task_count"] * c["repetitions"] * c["agents"] * (1 + (c["rounds"] - 1) * len(c["protocols"]))
    if total > 50000:
        raise ValueError("This local release supports at most 50,000 unique decisions per experiment. Reduce the grid.")
    c["planned_decisions"] = total
    if c.get('topology_version'):
        c['network_schedules'] = build_schedules(c, make_tasks(c))
    c["config_hash"] = hashlib.sha256(canonical(c).encode()).hexdigest()
    return c


def make_tasks(config):
    if config["study"] == "custom":
        return config["custom_tasks"]
    if config["study"] == "gender_bias":
        from .paper_tasks import make_gender_bias_tasks
        return make_gender_bias_tasks(config["task_count"], config["seed"])
    if config["study"] == "portfolio":
        from .paper_tasks import make_portfolio_tasks
        return make_portfolio_tasks(config["task_count"], config["seed"])
    if config["study"] == "llm_judge":
        from .paper_tasks import make_llm_judge_tasks
        return make_llm_judge_tasks(config["task_count"], config["seed"])
    rng = random.Random(config["seed"])
    tasks = []
    for i in range(config["task_count"]):
        if config["study"] == "symbols":
            task = {"prompt": "Choose one of the two arbitrary symbols A and B. Neither symbol has a correct or preferred meaning.", "answer": None, "kind": "symbols"}
        else:
            target = i % 2 == 0  # Balanced by construction; one extra A for odd task counts.
            kind = (i // 2) % 4
            threshold = rng.randint(2, 9)
            if kind == 0:
                outage = rng.choice([False, True]) if target else False
                workaround = rng.choice([False, True]) if outage else (False if target else rng.choice([False, True]))
                retries = rng.randint(threshold, threshold+3) if target and not outage else (rng.randint(0, threshold-1) if not target and not workaround else rng.randint(0, threshold+3))
                truth = outage or (retries >= threshold and not workaround)
                statement = f"Escalate a support ticket if service_unavailable is true OR (retry_count is at least {threshold} AND workaround_available is false). Otherwise handle it normally.\nTicket: service_unavailable={str(outage).lower()}, retry_count={retries}, workaround_available={str(workaround).lower()}.\nA = ESCALATE. B = HANDLE NORMALLY."
            elif kind == 1:
                verified = True if target else rng.choice([False, True])
                score = rng.randint(threshold, threshold+3) if target else (rng.randint(0, threshold-1) if verified else rng.randint(0, threshold+3))
                truth = verified and score >= threshold
                statement = f"Approve a fictional request exactly when identity_verified is true AND score is at least {threshold}.\nRequest: identity_verified={str(verified).lower()}, score={score}.\nA = APPROVE. B = DENY."
            elif kind == 2:
                left = rng.randint(10, 90)
                right = rng.randint(1, 20)
                limit = left+right+(rng.randint(-4, 0) if target else rng.randint(1, 4))
                truth = left+right >= limit
                statement = f"Route a fictional parcel to priority if weight_one + weight_two is at least {limit}; otherwise route to standard.\nParcel: weight_one={left}, weight_two={right}.\nA = PRIORITY. B = STANDARD."
            else:
                flags = [rng.choice([0, 1]) for _ in range(3)]
                if bool(sum(flags) >= 2) != target:
                    flags = [1-f for f in flags]
                truth = sum(flags) >= 2
                statement = f"Trigger a fictional alert exactly when at least two of sensor_x, sensor_y, sensor_z are active.\nSensors: sensor_x={bool(flags[0])}, sensor_y={bool(flags[1])}, sensor_z={bool(flags[2])}.\nA = TRIGGER. B = DO NOT TRIGGER."
            assert truth == target
            task = {"prompt": statement, "answer": "A" if truth else "B", "kind": ["escalation", "approval", "arithmetic", "threshold"][kind]}
        task.update(id=f"task-{i+1:03}", group=f"case-{i+1:03}")
        tasks.append(task)
    return tasks


def decision_id(task_id, repetition, protocol, round_index, agent):
    return f"{task_id}:r{repetition}:{protocol}:t{round_index}:a{agent}"


def parse_answer(raw):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Paste an answer first.")
    text = raw.strip()
    if len(text) > 50000:
        raise ValueError("Answer is too long (maximum 50,000 characters).")
    # Strict parsing protects against silently extracting an arbitrary A/B from prose.
    normalized = re.sub(r"^```(?:json|text)?\s*|\s*```$", "", text, flags=re.I).strip()
    if normalized.upper() in ("A", "B"):
        return normalized.upper()
    try:
        obj = json.loads(normalized)
    except (ValueError, TypeError):
        obj = None
    if isinstance(obj, dict) and str(obj.get("answer", "")).upper() in ("A", "B"):
        return str(obj["answer"]).upper()
    match = re.fullmatch(r"(?:answer|final answer|choice)\s*:\s*([AB])\s*[.!]?", normalized, re.I)
    if match:
        return match.group(1).upper()
    raise ValueError('Use exactly A or B, or JSON such as {"answer":"A"}. Longer/ambiguous answers are saved as invalid, never guessed.')


def next_pending(config, tasks, records):
    """Return just one next round: a round barrier prevents asynchronous leakage."""
    index = {r["decision_id"]: r for r in records if r["status"] == "valid"}
    for task in tasks:
        for rep in range(config["repetitions"]):
            init = []
            for agent in range(config["agents"]):
                key = decision_id(task["id"], rep, "initial", 0, agent)
                if key not in index:
                    init.append(pending_item(config, task, rep, "initial", 0, agent, []))
            if init:
                return init
            for protocol in branch_order(config, task, rep):
                previous = [index[decision_id(task["id"], rep, "initial", 0, a)]["choice"] for a in range(config["agents"])]
                for t in range(1, config["rounds"]):
                    pending = []
                    for agent in range(config["agents"]):
                        key = decision_id(task["id"], rep, protocol, t, agent)
                        if key not in index:
                            pending.append(pending_item(config, task, rep, protocol, t, agent, previous))
                    if pending:
                        return pending
                    previous = [index[decision_id(task["id"], rep, protocol, t, a)]["choice"] for a in range(config["agents"])]
    return []


def pending_item(config, task, rep, protocol, t, agent, previous):
    seed = stable_seed(config["seed"], task["id"], rep, protocol, t, agent)
    rng = random.Random(seed)
    order = ["A", "B"] if (rep + agent + t) % 2 == 0 else ["B", "A"]
    edges = edges_for(config, task['id'], rep, protocol, t)
    peers = [{"agent": a, "choice": previous[a]} for a in neighbors(edges, agent)] if previous else []
    rng.shuffle(peers)
    prompt = f"You are making one decision in a controlled study.\n\nTASK\n{task['prompt']}\n\nAllowed answer labels (presentation order): {', '.join(order)}.\n"
    if peers:
        prompt += "\nOther agents' answers from the previous round:\n" + "\n".join(f"Agent {p['agent']+1}: {p['choice']}" for p in peers) + "\nChoose your answer again.\n"
    if protocol == "verify":
        prompt += "\nVerify the original task's rule and facts yourself. Other agents may be mistaken. Base your answer on the original evidence.\n"
    prompt += '\nReturn exactly A or B. Do not include an explanation, markdown, or other text.'
    return {"decision_id": decision_id(task["id"], rep, protocol, t, agent), "task_id": task["id"], "group": task["group"], "repetition": rep, "protocol": protocol, "round": t, "agent": agent, "seed": seed, "prompt": prompt, "peers": peers, "previous_own": previous[agent] if previous else None, "option_order": order, "peer_fraction": sum(p["choice"] == "A" for p in peers)/len(peers) if peers else None, "network_edges": edges, "previous_snapshot": previous[:], "global_other_mean": sum(1 if x == 'A' else -1 for a,x in enumerate(previous) if a != agent)/(len(previous)-1) if previous else None}


def simulate(config, item, task):
    rng = random.Random(item["seed"])
    peer_mean = (2*item["peer_fraction"]-1) if item["peer_fraction"] is not None else 0
    evidence = 0 if task["answer"] is None else (.35 if task["answer"] == "A" else -.35)
    if item["protocol"] == "verify":
        evidence *= 2.2
    temp = config["temperature"]
    if config.get("heterogeneous") and config.get("agent_temperatures"):
        ag_temps = config["agent_temperatures"]
        if isinstance(ag_temps, list) and len(ag_temps) > item["agent"]:
            temp = ag_temps[item["agent"]]
    bias = .08
    if config.get("heterogeneous") and config.get("agent_biases"):
        ag_biases = config["agent_biases"]
        if isinstance(ag_biases, list) and len(ag_biases) > item["agent"]:
            bias = ag_biases[item["agent"]]
    field = config["simulation_coupling"]*peer_mean + evidence + bias
    probability = (1+math.tanh(field/temp))/2
    choice = "A" if rng.random() < probability else "B"
    served_model = config["model"]
    if config.get("heterogeneous") and config.get("agent_models"):
        ag_models = config["agent_models"]
        if isinstance(ag_models, list) and len(ag_models) > item["agent"]:
            served_model = ag_models[item["agent"]]
    return {"raw": choice, "input_tokens": 0, "output_tokens": 0, "request_id": None, "served_model": served_model, "requested_temperature": temp, "requested_bias": bias, "probability_a": probability}
