"""Three-role controller; original prompts/decision flow, no rule fallback."""

import json
import math
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import hashlib

from .prompts import prompts_for_gamma_mode
from api.settings import MODEL


DEFAULT_ENDPOINT = None
INITIAL_ACTION = {
    "Np": 20,
    "Ne": 10,
    "epsilon_255": 16,
    "mdcs_gamma": 1.8,
    "rho": 0.9
}
LIMITS = {
    "Np": (5, 30), "Ne": (5, 30), "epsilon_255": (1, 16),
    "mdcs_gamma": (1.2, 2.4), "rho": (0, 1),
}
ROLE_FIELDS = {
    "transfer": ("Np", "Ne"),
    "iteration": ("epsilon_255", "mdcs_gamma"),
    "quality": ("rho",),
}
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
LINE = re.compile(r"^([A-Za-z_][A-Za-z_0-9]*)\s*=\s*(" + NUMBER + r")$")

# Whitelisting also protects against accidentally inserting target stopping
# measurements when the caller's experiment log contains additional fields.
FEEDBACK_ALIASES = {
    "S_before": ("source_asr_before", "S_before"),
    "S_after": ("source_asr_after", "S_after"),
    "M_before": ("source_margin_before", "M_before"),
    "M_after": ("source_margin_after", "M_after"),
    "Lm": ("quality_margin_loss", "Lm"),
    "OPS_before": ("ops_loss_before", "OPS_before"),
    "OPS_after": ("ops_loss_after", "OPS_after"),
    "Lops": ("quality_ops_loss", "Lops"),
    "F_before": ("flat_before", "F_before"),
    "F_after": ("flat_after", "F_after"),
    "Lq": ("quality_asr_loss", "Lq"),
    "G_active": ("gamma_active_fraction", "G_active"),
    "G_sensitive": ("gamma_sensitive_fraction", "G_sensitive"),
}
BATCH_FIELDS = ("source_model", "batch_size", "completed_rounds", "batch_index")


class ControllerError(RuntimeError):
    """A failed real-model decision. ``trace`` contains completed role calls."""

    def __init__(self, message, trace=None):
        super().__init__(message)
        self.trace = trace or []


def parse_action(text, role, gamma_mode=None):
    """Accept exactly the role's plain assignment lines, without clamping."""
    if role not in ROLE_FIELDS or not isinstance(text, str):
        raise ValueError("Unknown role or non-text response")
    lines = text.strip().splitlines()
    fields = ROLE_FIELDS[role]
    if len(lines) != len(fields):
        raise ValueError("Expected exactly %d assignment lines" % len(fields))
    result = {}
    for line in lines:
        match = LINE.fullmatch(line.strip())
        if not match:
            raise ValueError("Response must contain only plain numeric assignments")
        field, token = match.groups()
        if field not in fields or field in result:
            raise ValueError("Unexpected or duplicate action field")
        if field in ("Np", "Ne") and not re.fullmatch(r"[+-]?\d+", token):
            raise ValueError("Sampling counts must use integer syntax")
        try:
            value = Decimal(token)
        except InvalidOperation as exc:
            raise ValueError("Invalid number") from exc
        lo, hi = LIMITS[field]
        if not value.is_finite() or not Decimal(str(lo)) <= value <= Decimal(str(hi)):
            raise ValueError("Action field outside its allowed range: " + field)
        if field == "mdcs_gamma" and gamma_mode == "fixed" and value != Decimal("1.8"):
            raise ValueError("This arm requires mdcs_gamma=1.8; response was not accepted")
        native = int(value) if field in ("Np", "Ne") else float(value)
        if not math.isfinite(native):
            raise ValueError("Non-finite action")
        result[field] = native
    if set(result) != set(fields):
        raise ValueError("Missing required action field")
    return result


def validate_action(action, gamma_mode=None):
    if set(action) != set(INITIAL_ACTION):
        raise ValueError("A complete action must contain exactly the five parameters")
    clean = {}
    for role, fields in ROLE_FIELDS.items():
        for name in fields:
            if isinstance(action[name], bool):
                raise ValueError("Boolean action is invalid")
        lines = "\n".join("%s = %s" % (name, action[name]) for name in fields)
        clean.update(parse_action(lines, role, gamma_mode=gamma_mode))
    return clean


def _feedback(values):
    values = values or {}
    clean = {}
    for label, aliases in FEEDBACK_ALIASES.items():
        clean[label] = None
        for name in aliases:
            value = values.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if math.isfinite(value):
                    clean[label] = value
                    break
    return clean


def _fields(values):
    return "; ".join("%s=%s" % (k, "unavailable" if v is None else v)
                     for k, v in values.items())


def _history(records):
    lines = []
    for item in records or []:
        action = item.get("action", item.get("actual_action", item.get("parameters", {})))
        action = {k: action[k] for k in INITIAL_ACTION if k in action}
        before = _feedback(item.get("state_before", {}))
        after = _feedback(item.get("feedback", item.get("state_after", item)))
        lines.append("Round %s | state before: %s | executed: %s | result: %s" % (
            item.get("round", item.get("iteration", "unavailable")),
            _fields(before), _fields(action) or "unavailable", _fields(after)))
    return "\n".join(lines) if lines else "No completed updates."


class ThreeAgentController:
    """Sequential transfer -> iteration -> quality calls to one fixed model.

    ``decide(last_parameters, feedback, executed_history, batch_info)`` returns
    ``(complete_action_dict, role_trace_list)``. The caller initializes the first
    image update with INITIAL_ACTION and supplies its completed feedback before
    calling this method. There is deliberately no API-failure rule fallback.
    """

    def __init__(self, backend, model=MODEL, timeout=900,
                 max_attempts_per_role=6, temperature=0.1, max_tokens=128,
                 enable_thinking=False, audit_path=None, gamma_mode="adaptive",
                 initial_epsilon=16, initial_rho=0.9, initial_gamma=1.8):
        if gamma_mode != "adaptive" or model != backend.model:
            raise ValueError("Invalid gamma mode or API model")
        self.gamma_mode=gamma_mode
        self.prompts=prompts_for_gamma_mode(gamma_mode)
        self.client=backend
        self.endpoint=backend.base_url
        self.model=model
        self.timeout=float(timeout)
        self.max_attempts=int(max_attempts_per_role)
        self.temperature=float(temperature)
        self.max_tokens=int(max_tokens)
        if enable_thinking:raise ValueError("This experiment keeps thinking disabled")
        self.enable_thinking=False
        self.audit_path=Path(audit_path) if audit_path else None
        self.initial_action=validate_action(dict(INITIAL_ACTION,epsilon_255=initial_epsilon,rho=initial_rho,mdcs_gamma=initial_gamma),gamma_mode)
        if self.initial_action != dict(Np=20, Ne=10, epsilon_255=16, mdcs_gamma=1.8, rho=0.9):
            raise ValueError('The main-experiment prompt files require the paper initial settings')
        self.backend=self._exchange({"operation":"identity"})["backend"]
        if self.backend["model"]!=self.model or self.backend["state"]!="ready":
            raise ValueError("Wrong API model or backend not ready")

    def _exchange(self, request):
        return self.client.exchange(request)

    def _audit(self, record):
        if self.audit_path:
            self.audit_path.parent.mkdir(parents=True,exist_ok=True)
            with self.audit_path.open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                stream.flush()

    def _request_role(self, role, prompt):
        errors=[]
        for attempt in range(1,self.max_attempts+1):
            seed=int(hashlib.sha256((prompt+str(attempt)).encode()).hexdigest()[:8],16)
            started=time.monotonic()
            record=dict(role=role,attempt=attempt,requested_model=self.model,prompt=prompt,
                        gamma_mode=self.gamma_mode,transport="OpenAI-compatible HTTPS",seed=seed)
            try:
                data=self._exchange(dict(prompt=prompt,seed=seed,max_tokens=self.max_tokens,temperature=self.temperature))
                if not data.get("ok", True):
                    raise RuntimeError(data.get("error", "API request failed"))
                if data.get("model_identity")!=self.backend["model_identity"]:
                    raise ValueError("API model identity changed")
                record.update(returned_model=data["model"],raw_response=data["text"],
                    usage={k:data[k] for k in ("prompt_tokens","completion_tokens")},
                    model_identity=data["model_identity"],reasoning_present=data.get("reasoning_present",False),request_id=data.get("request_id"),system_fingerprint=data.get("system_fingerprint"),provider_usage=data.get("usage",{}),api_attempts=data.get("attempts"),seed_supported=False)
                parsed=parse_action(data["text"],role,gamma_mode=self.gamma_mode)
            except Exception as exc:
                record.update(status="invalid_response_or_api_error",error=type(exc).__name__+": "+str(exc),
                              elapsed_seconds=time.monotonic()-started)
                self._audit(record);errors.append(record)
                continue
            record.update(status="success",proposed_action=parsed,actual_action=parsed,
                          elapsed_seconds=time.monotonic()-started,prior_attempts=errors)
            self._audit(record)
            return parsed,record
        raise ControllerError("No valid %s action after %d API model attempts"%(role,self.max_attempts),errors)

    def decide(self, last_parameters, feedback, executed_history, batch_info):
        last = validate_action(last_parameters or INITIAL_ACTION, gamma_mode=self.gamma_mode)
        safe_batch = {k: batch_info.get(k) for k in BATCH_FIELDS if k in batch_info}
        text = {"batch_info": _fields(safe_batch), "last_parameters": _fields(last),
                "feedback": _fields(_feedback(feedback)), "history": _history(executed_history)}
        result, trace = {}, []
        try:
            selected, record = self._request_role("transfer", self.prompts["transfer"].format(**text))
            result.update(selected); trace.append(record)
            selected, record = self._request_role("iteration", self.prompts["iteration"].format(
                **text, planned_sampling=_fields(result)))
            result.update(selected); trace.append(record)
            selected, record = self._request_role("quality", self.prompts["quality"].format(
                **text, planned_parameters=_fields(result)))
            result.update(selected); trace.append(record)
        except ControllerError as exc:
            raise ControllerError(str(exc), trace + exc.trace) from exc
        return validate_action(result, gamma_mode=self.gamma_mode), trace


# Both names describe the same controller; runner code may use the shorter form.
TriAgentController = ThreeAgentController

