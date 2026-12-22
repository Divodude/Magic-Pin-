"""
Vera Bot — magicpin AI Challenge
FastAPI server exposing all 5 required endpoints.
"""
from __future__ import annotations
import os
import time
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait

from fastapi import FastAPI
from fastapi.responses import JSONResponse
import json as _json
from pathlib import Path as _Path
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from composer import compose, strip_urls
from conversation_handlers import respond, is_auto_reply, is_hostile

# ---------------------------------------------------------------------------
# In-memory stores
# ---------------------------------------------------------------------------

START_TIME = time.time()

# (scope, context_id) → {"version": int, "payload": dict}
contexts: Dict[tuple, Dict] = {}

# conversation_id → full state dict
conversations: Dict[str, Dict] = {}

# merchant_id → consecutive auto-reply count (persists across conv IDs)
# The judge sends each auto-reply turn on a DIFFERENT conv_id, so we track
# at merchant level to properly detect the pattern.
merchant_auto_reply_counts: Dict[str, int] = {}

# suppression keys already sent this session (dedup)
sent_suppression_keys: set = set()

# merchants who went hostile — no further proactive sends to them at all
# (phase-4 spec: "suppressing all future triggers for this merchant")
hostile_merchants: set = set()

# Global lock protecting the shared state dicts/sets above (contexts, conversations,
# sent_suppression_keys, hostile_merchants, merchant_auto_reply_counts) from read-modify-
# write races. FastAPI runs sync route handlers in a thread pool, and /v1/tick
# deliberately runs multiple jobs concurrently (see below) -- without this, two
# overlapping requests (e.g. two /v1/context pushes for the same key, or a /v1/tick and
# /v1/reply landing at the same moment) could race on a "check current value, then write"
# sequence and silently lose an update. Scoped tightly around the actual dict/set
# operations only -- NEVER held across an LLM call, which would serialize requests and
# undo the concurrency work in /v1/tick.
_state_lock = threading.Lock()

# Global cap on concurrent LLM calls across ALL in-flight /v1/tick and /v1/reply requests
# combined -- not per-request. Observed failure mode: the judge's client-side timeout
# fires and it sends a NEW tick request while the OLD one is still running server-side;
# each request's own thread pool then stacks on top of the others, and on a
# resource-constrained free-tier host this pile-up starves every thread of CPU time
# badly enough that even a 10s per-call network timeout takes 20-30s of wall-clock time
# to actually fire. A process-wide semaphore bounds total concurrent LLM work regardless
# of how many HTTP requests are simultaneously in flight.
GLOBAL_LLM_CONCURRENCY = int(os.getenv("GLOBAL_LLM_CONCURRENCY", "3"))
_llm_semaphore = threading.Semaphore(GLOBAL_LLM_CONCURRENCY)

# Hard wall-clock budget for the whole /v1/tick handler. The judge's spec budget is 30s;
# stay well under it so there's time to serialize/return. If this deadline is hit before
# all eligible triggers have composed, return whatever completed in time rather than
# blocking further -- partial results beat a request that never returns at all.
TICK_DEADLINE_SECONDS = float(os.getenv("TICK_DEADLINE_SECONDS", "22"))

STATE_FILE = _Path(os.getenv("STATE_FILE", "bot_state.json"))

def _save_state():
    try:
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(_json.dumps({
            "contexts": [[list(k), v] for k, v in contexts.items()],
            "conversations": conversations,
            "suppression": sorted(sent_suppression_keys),
            "auto_counts": merchant_auto_reply_counts,
            "hostile_merchants": sorted(hostile_merchants),
        }), encoding="utf-8")
        tmp.replace(STATE_FILE)
    except Exception as e:
        print(f"[state] save failed: {e}")

def _load_state():
    if not STATE_FILE.exists():
        return
    try:
        s = _json.loads(STATE_FILE.read_text(encoding="utf-8"))
        for k, v in s.get("contexts", []):
            contexts[tuple(k)] = v
        conversations.update(s.get("conversations", {}))
        sent_suppression_keys.update(s.get("suppression", []))
        merchant_auto_reply_counts.update(s.get("auto_counts", {}))
        hostile_merchants.update(s.get("hostile_merchants", []))
        print(f"[state] restored {len(contexts)} contexts, {len(conversations)} conversations")
    except Exception as e:
        print(f"[state] load failed: {e}")

_load_state()

app = FastAPI(title="Vera Bot", version="1.2.0")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

def _get_payload(scope: str, context_id: str) -> Optional[dict]:
    entry = contexts.get((scope, context_id))
    return entry["payload"] if entry else None

def _get_merchant(merchant_id: str) -> Optional[dict]:
    return _get_payload("merchant", merchant_id)

def _get_category_for_merchant(merchant: dict) -> Optional[dict]:
    return _get_payload("category", merchant.get("category_slug", ""))

def _get_customer(customer_id: str) -> Optional[dict]:
    return _get_payload("customer", customer_id)

def _get_trigger(trigger_id: str) -> Optional[dict]:
    return _get_payload("trigger", trigger_id)

def _context_counts() -> dict:
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _) in contexts:
        if scope in counts:
            counts[scope] += 1
    return counts

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ContextBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: Dict[str, Any]
    delivered_at: str

class TickBody(BaseModel):
    now: str
    available_triggers: List[str] = []

class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: str
    turn_number: int = 1

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/v1/healthz")
def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": _context_counts(),
    }


@app.get("/v1/metadata")
def metadata():
    return {
        "team_name": os.getenv("TEAM_NAME", "Divodude"),
        "team_members": [os.getenv("TEAM_MEMBER_1", "Divodude")],
        "model": os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
        "approach": (
            "4-context LLM composer (category+merchant+trigger+customer) with per-trigger-kind "
            "prompt dispatch, 320-character body cap, hard URL guard, and a checklist-driven "
            "system prompt (mandatory source citations, named-provenance numbers, single "
            "last-sentence CTA, category vocabulary). Rule-based auto-reply detection "
            "(merchant-level counter survives conv_id changes), intent-transition routing, "
            "hostile-message handling with merchant-level suppression, deterministic "
            "customer-facing slot booking. Adaptive to context version updates; deterministic "
            "fallback composer with real payload-derived facts when the LLM is unavailable."
        ),
        "contact_email": os.getenv("TEAM_EMAIL", "liveg6740@gmail.com"),
        "version": "2.0.0",
        "submitted_at": _now_iso(),
    }


@app.post("/v1/context")
def push_context(body: ContextBody):
    valid_scopes = {"category", "merchant", "customer", "trigger"}
    if body.scope not in valid_scopes:
        return JSONResponse(status_code=400, content={
            "accepted": False, "reason": "invalid_scope",
            "details": f"scope must be one of {sorted(valid_scopes)}"})

    key = (body.scope, body.context_id)
    with _state_lock:
        current = contexts.get(key)

        if current and current["version"] > body.version:
            return JSONResponse(status_code=409, content={
                "accepted": False, "reason": "stale_version",
                "current_version": current["version"]})

        # same version = idempotent re-push → accept silently (spec requirement)
        if not (current and current["version"] == body.version):
            contexts[key] = {"version": body.version, "payload": body.payload}
    _save_state()
    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": _now_iso(),
    }


@app.post("/v1/tick")
def tick(body: TickBody):
    _t0 = time.time()
    print(f"[TICK] start, {len(body.available_triggers)} triggers requested: {body.available_triggers}")
    # Two passes: (1) fast, sequential eligibility checks (pure in-memory lookups,
    # negligible latency) to build the list of triggers actually worth composing for,
    # then (2) run the slow part -- compose(), which can make real LLM calls -- for
    # ALL eligible triggers CONCURRENTLY rather than one at a time. With up to 5+
    # triggers per tick and compose() now able to make 2 sequential LLM calls each
    # (initial + retry-on-fabrication), sequential processing could blow past the
    # judge's 30s-per-call budget even at Groq's speed. Concurrency bounds total
    # latency to roughly the slowest single trigger, not the sum of all of them.
    eligible = []  # list of (trg_id, sup_key, merchant_id, customer_id, conv_id, trg, merchant, category, customer)

    with _state_lock:
        for trg_id in body.available_triggers:
            trg = _get_trigger(trg_id)
            if not trg:
                continue

            sup_key = trg.get("suppression_key", "")
            if sup_key in sent_suppression_keys:
                continue

            merchant_id = trg.get("merchant_id")
            customer_id = trg.get("customer_id")
            if not merchant_id:
                continue
            if merchant_id in hostile_merchants:
                continue

            conv_id = f"conv_{merchant_id}_{trg_id}"
            existing_conv = conversations.get(conv_id)
            if existing_conv and (existing_conv.get("ended") or
                                  existing_conv.get("reserved") or
                                  len(existing_conv.get("turns", [])) > 0):
                continue

            merchant = _get_merchant(merchant_id)
            if not merchant:
                continue

            category = _get_category_for_merchant(merchant)
            if not category:
                continue

            customer = _get_customer(customer_id) if customer_id else None

            # Reserve immediately, inside the lock: this closes a real race we observed
            # happen tonight (the judge's client timed out and retried while an earlier
            # /v1/tick was still processing the same trigger) -- without this, the same
            # trigger could be picked up as "eligible" by two overlapping tick calls and
            # composed twice. A bare reservation with no turns would NOT have been
            # skipped by the pre-existing check above, so it needs its own explicit flag.
            conversations[conv_id] = {"reserved": True, "turns": [], "merchant_id": merchant_id,
                                       "customer_id": customer_id, "trigger_id": trg_id,
                                       "ended": False}
            if sup_key:
                sent_suppression_keys.add(sup_key)

            eligible.append((trg_id, sup_key, merchant_id, customer_id, conv_id, trg, merchant, category, customer))
            if len(eligible) >= 20:
                break

    print(f"[TICK] eligibility pass done at +{time.time()-_t0:.2f}s, {len(eligible)} eligible: {[e[0] for e in eligible]}")

    def _compose_job(job):
        trg_id = job[0]
        _jt0 = time.time()
        # Global semaphore, not per-tick-call: caps TOTAL concurrent LLM work across
        # every in-flight request on this process, preventing the pile-up described above.
        acquired = _llm_semaphore.acquire(timeout=max(0.1, TICK_DEADLINE_SECONDS - (time.time() - _t0)))
        if not acquired:
            print(f"[TICK]   job {trg_id} could not acquire LLM slot in time, skipping")
            return job, None, TimeoutError("global LLM concurrency slot unavailable in time")
        try:
            print(f"[TICK]   job {trg_id} starting compose() (waited {time.time()-_jt0:.2f}s for slot)")
            r = compose(job[7], job[6], job[5], job[8], allow_retry=False)
            print(f"[TICK]   job {trg_id} compose() done in {time.time()-_jt0:.2f}s total")
            return job, r, None
        except Exception as e:
            print(f"[TICK]   job {trg_id} compose() FAILED after {time.time()-_jt0:.2f}s: {e}")
            return job, None, e
        finally:
            _llm_semaphore.release()

    actions = []
    if eligible:
        # Free-tier hosts (Render free, etc.) have very limited RAM/CPU. A high thread
        # count here -- each holding its own LLM connection open -- can spike memory
        # enough to get the whole container killed and restarted (observed in testing:
        # /v1/healthz itself started timing out, and uptime_seconds reset to near-zero,
        # meaning the process had crashed and Render restarted it). 3 is gentle enough
        # to stay stable on constrained hosts while still meaningfully beating fully
        # sequential processing. The real concurrency cap is the global semaphore above;
        # this pool size just bounds how many jobs from THIS call queue up waiting for it.
        max_workers = int(os.getenv("TICK_MAX_WORKERS", "3"))
        print(f"[TICK] launching thread pool, max_workers={min(len(eligible), max_workers)}, at +{time.time()-_t0:.2f}s")
        # NOT using `with ThreadPoolExecutor(...) as pool:` deliberately -- its __exit__
        # calls shutdown(wait=True), which blocks until every submitted job finishes
        # regardless of our deadline below, defeating the whole point of the deadline.
        pool = ThreadPoolExecutor(max_workers=min(len(eligible), max_workers))
        try:
            futures = [pool.submit(_compose_job, job) for job in eligible]

            # Hard deadline: don't block past the budget waiting for stragglers. Whatever
            # hasn't completed by then is simply not included -- better than a request
            # that never returns and gets abandoned by the client (which is exactly what
            # was compounding the pile-up).
            remaining = max(0.1, TICK_DEADLINE_SECONDS - (time.time() - _t0))
            done, not_done = futures_wait(futures, timeout=remaining)
            if not_done:
                print(f"[TICK] deadline hit at +{time.time()-_t0:.2f}s, {len(not_done)} job(s) still running -- returning partial results")

            for fut in done:
                job, result, err = fut.result()
                trg_id, sup_key, merchant_id, customer_id, conv_id, trg, merchant, category, customer = job
                print(f"[TICK]   collected result for {trg_id} at +{time.time()-_t0:.2f}s")

                if err is not None:
                    print(f"[TICK] Compose error for {trg_id}: {err}")
                    with _state_lock:
                        conversations.pop(conv_id, None)
                        if sup_key:
                            sent_suppression_keys.discard(sup_key)
                    continue
                if result is None:
                    with _state_lock:
                        conversations.pop(conv_id, None)
                        if sup_key:
                            sent_suppression_keys.discard(sup_key)
                    continue

                body_text = result.get("body", "").strip()
                if not body_text:
                    with _state_lock:
                        conversations.pop(conv_id, None)
                        if sup_key:
                            sent_suppression_keys.discard(sup_key)
                    continue

                kind = trg.get("kind", "generic")
                owner = merchant.get("identity", {}).get("owner_first_name", "")
                mname = merchant.get("identity", {}).get("name", "")
                send_as = result.get("send_as", "vera")
                if customer_id:
                    send_as = "merchant_on_behalf"

                # compose() already caps length at 320. Re-run the URL guard defensively.
                body_text = strip_urls(body_text)
                if not body_text:
                    with _state_lock:
                        conversations.pop(conv_id, None)
                        if sup_key:
                            sent_suppression_keys.discard(sup_key)
                    continue

                action_entry = {
                    "conversation_id": conv_id,
                    "merchant_id": merchant_id,
                    "send_as": send_as,
                    "trigger_id": trg_id,
                    "template_name": f"vera_{kind}_v1",
                    "template_params": [owner or mname, body_text[:80], ""],
                    "body": body_text,
                    "cta": result.get("cta", "open_ended"),
                    "suppression_key": result.get("suppression_key", sup_key),
                    "rationale": result.get("rationale", ""),
                }
                if customer_id:
                    action_entry["customer_id"] = customer_id
                actions.append(action_entry)

                _payload = trg.get("payload", {})
                _slots_raw = _payload.get("available_slots") or _payload.get("next_session_options") or []
                with _state_lock:
                    conversations[conv_id] = {
                        "slots": [s.get("label", str(s)) if isinstance(s, dict) else str(s) for s in _slots_raw],
                        "turns": [{"from": "bot", "msg": body_text}],
                        "merchant_id": merchant_id,
                        "customer_id": customer_id,
                        "trigger_id": trg_id,
                        "trigger_kind": kind,
                        "ended": False,
                        "turn_number": 1,
                        "auto_reply_count": 0,
                    }
                    if sup_key:
                        sent_suppression_keys.add(sup_key)  # already added at reservation; idempotent

                if len(actions) >= 20:
                    break

            # Deadline-abandoned jobs (still running when we stopped waiting) were
            # reserved during the eligibility pass but will never reach the loop above --
            # release their reservation so a future tick can pick the trigger back up
            # instead of it being stuck "reserved" forever.
            if not_done:
                with _state_lock:
                    for fut in not_done:
                        # We don't have the job tuple for a still-running future directly,
                        # but futures_wait preserves order with `futures`/`eligible`.
                        idx = futures.index(fut)
                        _trg_id, _sup_key, _mid, _cid, _conv_id, *_ = eligible[idx]
                        conversations.pop(_conv_id, None)
                        if _sup_key:
                            sent_suppression_keys.discard(_sup_key)
        finally:
            # wait=False: don't block here either. Any not_done jobs keep running in the
            # background and will release their semaphore slot / update nothing shared
            # once they finish (they were never added to `actions`/`conversations` since
            # we only iterated `done` above) -- effectively just wasted work, not a hang.
            pool.shutdown(wait=False)

    print(f"[TICK] all jobs collected at +{time.time()-_t0:.2f}s, calling _save_state()")
    _save_state()
    print(f"[TICK] done, returning {len(actions)} actions at +{time.time()-_t0:.2f}s total")
    return {"actions": actions}


@app.post("/v1/reply")
def reply(body: ReplyBody):
    conv_id = body.conversation_id
    merchant_message = body.message.strip()
    merchant_id = body.merchant_id
    customer_id = body.customer_id

    with _state_lock:
        # Fetch or create conversation state
        conv = conversations.get(conv_id)
        if not conv:
            conv = {
                "turns": [],
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "trigger_id": "",
                "trigger_kind": "unknown",
                "ended": False,
                "turn_number": body.turn_number,
                "auto_reply_count": 0,
            }
            conversations[conv_id] = conv

        if conv.get("ended"):
            return {"action": "end", "rationale": "Conversation already ended."}

        # Safety: end after 10 turns
        if body.turn_number > 10:
            conv["ended"] = True
            return {"action": "end", "rationale": "Maximum conversation turns reached."}

        resolved_merchant_id = conv.get("merchant_id") or merchant_id

        # --- Merchant-level auto-reply tracking ---
        # CRITICAL: the judge sends each turn on a different conv_id, so we must
        # track consecutive auto-replies at the merchant level, not per-conversation.
        if resolved_merchant_id:
            if is_auto_reply(merchant_message):
                merchant_auto_reply_counts[resolved_merchant_id] = \
                    merchant_auto_reply_counts.get(resolved_merchant_id, 0) + 1
            else:
                merchant_auto_reply_counts[resolved_merchant_id] = 0
            # Write it into conv so conversation_handlers.py sees it
            conv["auto_reply_count"] = merchant_auto_reply_counts[resolved_merchant_id]

        # Record incoming turn
        conv["turns"].append({"from": body.from_role, "msg": merchant_message})
        conv["turn_number"] = body.turn_number
        conv["from_role"] = body.from_role
        resolved_customer_id = conv.get("customer_id") or customer_id
        conv["customer_id"] = resolved_customer_id

    # Everything below reads contexts (safe: plain dict .get() reads are atomic under the
    # GIL) and may make an LLM call -- deliberately OUTSIDE the lock so a slow LLM call
    # here can't block other requests from acquiring _state_lock.
    merchant = _get_merchant(resolved_merchant_id) if resolved_merchant_id else None
    category = _get_category_for_merchant(merchant) if merchant else None
    customer = _get_customer(resolved_customer_id) if resolved_customer_id else None
    trigger = _get_trigger(conv.get("trigger_id")) if conv.get("trigger_id") else None

    # Same global semaphore as /v1/tick -- a concurrent tick batch and a reply call
    # shouldn't be able to independently stack extra LLM load on top of each other.
    _reply_t0 = time.time()
    if _llm_semaphore.acquire(timeout=max(0.1, 25 - (time.time() - _reply_t0))):
        try:
            result = respond(conv, merchant_message, merchant=merchant, category=category, trigger=trigger)
        finally:
            _llm_semaphore.release()
    else:
        result = {"action": "wait", "wait_seconds": 30,
                  "rationale": "LLM capacity busy with other in-flight requests; backing off briefly."}

    with _state_lock:
        action = result.get("action", "send")
        if action == "send":
            conv["turns"].append({"from": "bot", "msg": result.get("body", "")})
        elif action == "end":
            conv["ended"] = True
            # Also clear the merchant auto-reply count so future conversations start fresh
            if resolved_merchant_id:
                merchant_auto_reply_counts.pop(resolved_merchant_id, None)
                if result.get("suppress_merchant"):
                    hostile_merchants.add(resolved_merchant_id)

    response = {"action": action, "rationale": result.get("rationale", "")}
    if action == "send":
        response["body"] = result.get("body", "")
        response["cta"] = result.get("cta", "open_ended")
    elif action == "wait":
        response["wait_seconds"] = result.get("wait_seconds", 3600)

    _save_state()
    return response


@app.post("/v1/teardown")
def teardown():
    contexts.clear()
    conversations.clear()
    sent_suppression_keys.clear()
    merchant_auto_reply_counts.clear()
    hostile_merchants.clear()
    return {"wiped": True}
