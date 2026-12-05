"""Resumable single-call worker; no background inference until explicitly started."""
import os
import threading
import time
from .experiment import PROVIDERS, next_pending, parse_answer, simulate
from .providers import ProviderError, cost_of, generate, reserve_cost
from .store import now


class Runner:
    def __init__(self, store):
        self.store = store
        self.jobs = {}
        self.lock = threading.RLock()

    def live(self, ident):
        with self.lock:
            job = self.jobs.get(ident)
            if not job:
                return {"active": False}
            return {"active": job["thread"].is_alive(), "message": job.get("message", ""), "current": job.get("current"), "next_call_at": job.get("next_call_at")}

    def start(self, ident, key=""):
        with self.lock:
            if self.live(ident)["active"]:
                raise ValueError("This experiment is already running.")
            # Bound the local server to one inference worker across all experiments.
            if any(j["thread"].is_alive() for j in self.jobs.values()):
                raise ValueError("Pause the active experiment before starting another.")
            exp = self.store.get(ident)
            c = exp["config"]
            if c["mode"] == "manual":
                raise ValueError("Manual experiments advance when you paste an answer.")
            if not next_pending(c, exp["tasks"], exp["decisions"]):
                raise ValueError("This experiment is already complete.")
            if c["mode"] == "api":
                key = key.strip() or os.environ.get(PROVIDERS[c["provider"]]["env"], "")
                if not key and c["provider"] != "custom":
                    raise ValueError("Enter a provider API key or set its documented environment variable.")
                if not c["free_tier"] and (c["input_price"] <= 0 or c["output_price"] <= 0):
                    raise ValueError("Enter current input/output token prices, or explicitly select a free-tier run.")
            event = threading.Event()
            job = {"stop": event, "message": "Starting worker…", "current": None, "next_call_at": None}
            thread = threading.Thread(target=self._work, args=(ident, key, job), daemon=True, name=f"experiment-{ident}")
            job["thread"] = thread
            self.jobs[ident] = job
            self.store.status(ident, "running")
            thread.start()

    def pause(self, ident):
        with self.lock:
            job = self.jobs.get(ident)
            if job and job["thread"].is_alive():
                job["stop"].set()
                self.store.status(ident, "pausing")
                job["message"] = "Pausing after the current request is safely saved…"
            else:
                self.store.status(ident, "paused")

    def _work(self, ident, key, job):
        try:
            exp = self.store.get(ident)
            c, records = exp["config"], exp["decisions"]
            tasks = {t["id"]: t for t in exp["tasks"]}
            attempts = exp["attempts"]
            # Include unsuccessful attempts in budget accounting, not just saved votes.
            spent = sum(r.get("budget_charge_usd", r.get("cost_usd") or 0) for r in attempts)
            request_count = len(attempts)
            last_request = 0
            failures = 0
            while not job["stop"].is_set():
                pending = next_pending(c, exp["tasks"], records)
                if not pending:
                    self.store.status(ident, "complete")
                    job["message"] = "Collection complete. Results are ready."
                    return
                item = pending[0]
                job["current"] = {k: item[k] for k in ("task_id", "repetition", "protocol", "round", "agent")}
                reservation = reserve_cost(c, item["prompt"]) if c["mode"] == "api" else 0
                if c["mode"] == "api" and request_count >= c["request_limit"]:
                    self.store.status(ident, "paused", "Attempt limit reached. Existing decisions are saved. Clone the configuration with a larger limit if needed.")
                    return
                if c["mode"] == "api" and not c["free_tier"] and spent + reservation > c["budget_usd"]:
                    self.store.status(ident, "paused", "Local estimated spending limit reached. Provider billing may differ; saved data remains exportable. Clone with a new budget to extend the study.")
                    return
                gap = .035 if c["mode"] == "simulation" else 60/c["requests_per_minute"]
                wait = max(0, last_request+gap-time.monotonic())
                job["next_call_at"] = time.time()+wait
                job["message"] = "Waiting for the configured request interval…" if wait > .1 else "Collecting the next decision…"
                if job["stop"].wait(wait):
                    break
                last_request = time.monotonic()
                job["next_call_at"] = None
                job["message"] = "Sampling a synthetic agent…" if c["mode"] == "simulation" else "Waiting for the provider's response…"
                request_count += 1
                call_config = dict(c)
                if c.get("heterogeneous"):
                    ag_models = c.get("agent_models")
                    if isinstance(ag_models, list) and len(ag_models) > item["agent"]:
                        call_config["model"] = ag_models[item["agent"]]
                    ag_temps = c.get("agent_temperatures")
                    if isinstance(ag_temps, list) and len(ag_temps) > item["agent"]:
                        call_config["temperature"] = ag_temps[item["agent"]]
                    ag_biases = c.get("agent_biases")
                    if isinstance(ag_biases, list) and len(ag_biases) > item["agent"]:
                        call_config["bias"] = ag_biases[item["agent"]]
                try:
                    result = simulate(c, item, tasks[item["task_id"]]) if c["mode"] == "simulation" else generate(call_config, item["prompt"], key)
                except ProviderError as exc:
                    charge = reservation if exc.usage_unknown else 0
                    spent += charge
                    failed = {**item, "status": "error", "choice": None, "raw": "", "error": str(exc), "created": now(), "source": c["mode"], "usage_unknown": exc.usage_unknown, "budget_charge_usd": charge}
                    self.store.record(ident, failed, valid=False)
                    if exc.retryable and failures < 2:
                        failures += 1
                        delay = max(exc.retry_after, 2**failures)
                        job["message"] = f"Provider temporarily unavailable. Retry {failures}/2 in {delay:.0f}s…"
                        job["next_call_at"] = time.time()+delay
                        if job["stop"].wait(delay):
                            break
                        continue
                    self.store.status(ident, "error", str(exc))
                    return
                failures = 0
                amount = cost_of(c, result) if c["mode"] == "api" else 0
                charge = amount if amount is not None else reservation
                spent += charge
                payload = {**item, **result, "created": now(), "source": c["mode"], "requested_temperature": call_config["temperature"] if call_config["send_temperature"] else 0, "requested_bias": call_config["bias"], "cost_usd": amount, "budget_charge_usd": charge}
                if c["mode"] == "api" and not c.get("heterogeneous"):
                    models = {r.get("served_model") for r in records if r.get("served_model")}
                    providers = {r.get("served_provider") for r in records if r.get("served_provider")}
                    if (models and result.get("served_model") not in models) or (providers and result.get("served_provider") not in providers):
                        message = "The endpoint reported a different serving model or provider within this frozen study. The new response and usage were saved as an error attempt, not a vote. Use a pinned endpoint/new experiment rather than mixing populations."
                        payload.update(choice=None, status="error", error=message)
                        self.store.record(ident, payload, valid=False)
                        self.store.status(ident, "error", message)
                        return
                try:
                    payload["choice"] = parse_answer(result["raw"])
                    payload["status"] = "valid"
                except ValueError as exc:
                    payload.update(choice=None, status="invalid", error=str(exc))
                    self.store.record(ident, payload, valid=False)
                    self.store.status(ident, "error", "The model returned an invalid answer. Its raw output and any reported usage were saved. Check the attempt log; resume retries this decision without inventing a vote.")
                    return
                self.store.record(ident, payload)
                records.append(payload)
            complete = not next_pending(c, exp["tasks"], records)
            self.store.status(ident, "complete" if complete else "paused")
            job["message"] = "Collection complete." if complete else "Paused. All completed decisions are saved."
        except Exception:
            self.store.status(ident, "error", "The worker stopped unexpectedly. Saved decisions are intact. Inspect the server console before resuming.")
            import traceback
            traceback.print_exc()
        finally:
            job["current"] = None
            job["next_call_at"] = None
            # Keys remain only in this stack during execution, never in job or store.
            key = ""

    def submit_manual(self, ident, decision_id, raw):
        with self.lock, self.store.lock:
            exp = self.store.get(ident)
            if exp["config"]["mode"] != "manual":
                raise ValueError("Pasting answers is available only for manual experiments.")
            pending = next_pending(exp["config"], exp["tasks"], exp["decisions"])
            item = next((p for p in pending if p["decision_id"] == decision_id), None)
            if item is None:
                raise ValueError("This decision is not in the current round. Refresh the queue; completed answers cannot be overwritten.")
            payload = {**item, "raw": raw, "created": now(), "source": "manual", "served_model": exp["config"]["model"], "input_tokens": None, "output_tokens": None, "latency_ms": None, "cost_usd": None, "budget_charge_usd": 0}
            try:
                payload.update(choice=parse_answer(raw), status="valid")
            except ValueError as exc:
                payload.update(choice=None, status="invalid", error=str(exc))
                self.store.record(ident, payload, valid=False)
                raise
            self.store.record(ident, payload)
            done = not next_pending(exp["config"], exp["tasks"], exp["decisions"]+[payload])
            self.store.status(ident, "complete" if done else "collecting")
            return payload
