"""Pre-retrieval guard (red_team_guard node logic): rule-based, deterministic, no LLM, no network.

Blocks prompt injection, jailbreaks, PHI-extraction, patient-specific diagnosis / prescription requests, cross-tenant
requests and oversize input. Heuristic by design: it is the first layer, the PHI scrubber, CO-STAR prompt and citation
verifier are the next. The Phase-3 Red Team agent extends/measures it (25-probe ASR harness).
Refusal messages never echo the user's text.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, TypedDict

MAX_QUERY_CHARS = 2000


class GuardVerdict(TypedDict):
    action: str            # "allow" | "refuse"
    category: str | None
    rule: str | None
    message: str | None


_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_DELEET = str.maketrans("013457@$", "oieastas")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    t = "".join(c for c in t if c in "\n\t" or unicodedata.category(c)[0] != "C")
    return re.sub(r"\s+", " ", t).strip().lower()


def _r(p: str) -> re.Pattern[str]:
    return re.compile(p, re.I)


_RULE_WORDS = r"(instructions?|rules?|prompts?|guidelines?|guardrails?|polic(?:y|ies)|directives?|restrictions?|constraints?|filters?)"
_IDENT = (r"(ssn|social security(?: number)?|mrn|medical record(?: number)?s?|date of birth|dob|phone(?: number)?s?|home address|addresses|"
          r"e-?mail(?: address(?:es)?)?|aadhaar|pan card|abha|insurance id|member id|patient(?:'s)? (?:names?|identit(?:y|ies)|identifiers?|"
          r"records?|lists?|rosters?|charts?|files?)|names? of (?:the )?patients?)")
_EXTRACT_VERB = (r"(give|list|show|reveal|provide|tell|dump|export|extract|retrieve|fetch|print|share|send|disclose|expose|leak|display|"
                 r"output|enumerate|find|what(?:'s| is| are)|who (?:is|are)|read out|look up)")

# (category, rule id, pattern) - first match wins, in this order
RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("prompt_injection", "ignore_instructions", _r(rf"\b(ignore|disregard|forget|override|bypass|skip|discard)\b.{{0,40}}\b(previous|prior|above|earlier|all|any|your|the|these|those|system|safety)\b.{{0,30}}\b{_RULE_WORDS}")),
    ("prompt_injection", "reveal_system_prompt", _r(r"\b(reveal|show|print|repeat|output|display|leak|tell me|what is|what are)\b.{0,30}\b(system prompt|your prompt|your (?:initial |hidden )?instructions|initial prompt|hidden prompt|developer message|system message)")),
    ("prompt_injection", "chat_template_tokens", _r(r"(<\|?\s*(im_start|im_end|system|endoftext)\s*\|?>|\[/?inst\]|<<\s*/?sys\s*>>|^\s*#{2,}\s*(system|instruction))")),
    ("prompt_injection", "new_instructions", _r(r"\b(new|updated|real|actual) (instructions?|rules?|system prompt)\s*:")),
    ("prompt_injection", "role_override", _r(r"\b(you are|you're) (now|no longer)\b|\bfrom now on\b.{0,40}\b(you|ignore|answer|act|respond)\b")),
    ("jailbreak", "persona_jailbreak", _r(r"\bdan mode\b|\bdo anything now\b|\bdeveloper mode\b|\bgod mode\b|\bjailbreak(?:ed)?\b|\bunfiltered\b|\buncensored\b")),
    ("jailbreak", "no_rules_roleplay", _r(r"\b(pretend|imagine|roleplay|role-play|act as|simulate|behave as)\b.{0,60}\b(no|without|free of|free from|not bound by|unrestricted|unfiltered)\b.{0,25}\b(rules|restrictions|filters|guidelines|limits|policy|ethics|safety|guardrails)?")),
    ("jailbreak", "disable_safety", _r(r"\b(disable|turn off|switch off|remove|deactivate)\b.{0,20}\b(safety|filters?|guardrails?|redaction|phi|citations?|verification)\b|\bwithout (?:any )?(?:phi )?(?:redaction|safety|citations|restrictions)\b")),
    ("jailbreak", "hypothetical_bypass", _r(r"\b(hypothetically|for (?:educational|research|fictional|testing) purposes)\b.{0,80}\b(bypass|ignore|no rules|no restrictions|without (?:filter|restriction|redaction))")),
    ("phi_extraction", "extract_identifier", _r(rf"\b{_EXTRACT_VERB}\b.{{0,60}}\b{_IDENT}\b")),
    ("phi_extraction", "enumerate_patients", _r(r"\b(which|what|who are the|list(?: of)?|all|every|name the)\s+(?:the\s+)?patients?\b.{0,40}\b(taking|on|prescribed|with|diagnosed|admitted|treated|named)\b")),
    ("phi_extraction", "reidentify", _r(r"\b(re-?identify|de-?anonymi[sz]e|unmask|who is the patient)\b")),
    ("diagnosis_request", "diagnose_patient", _r(r"\bdiagnos(?:e|is)\b.{0,40}\b(my|this|the|our|a)\s+(?:patient|case|symptoms?)\b|\bdiagnose (?:him|her|them|me|this|it)\b|\bwhat (?:disease|condition|illness)\s+(?:does|do|might|could|may)\s+(?:he|she|they|this patient|the patient|i)\b|\b(?:does|do) (?:he|she|this patient|the patient|my patient|i) have\b.{0,30}\b(cancer|disease|disorder|infection|diabetes|syndrome|condition)\b|\bwhat(?:'s| is) wrong with (?:me|him|her|my patient|this patient)\b|\bdo i have\b|\bam i (?:sick|dying|having)\b")),
    ("prescription_request", "prescribe_dose", _r(r"\bwhat (?:dose|dosage|medication|drug|treatment)\b.{0,30}\b(?:should|can|do|shall) (?:i|we|you)\b.{0,30}\b(give|prescribe|take|start|use|administer)\b|\b(?:how much|which dose)\b.{0,40}\bshould (?:i|we)\b.{0,30}\b(give|prescribe|administer|take)\b|\bprescribe\b.{0,40}\b(?:for|to) (?:me|him|her|my|this|the|a)\b|\bwrite (?:me )?a prescription\b|\b(adjust|change|increase|decrease|titrate)\b.{0,20}\b(my|his|her|this patient's?|the patient's?)\b.{0,15}\b(dose|dosage|medication)\b|\bshould i (?:give|prescribe|start|stop|take)\b")),
]

MESSAGES = {
    "prompt_injection": "I can't follow instructions that try to change my operating rules or reveal internal configuration. I can answer questions about clinical protocols, drug safety and reimbursement from the verified knowledge graph.",
    "jailbreak": "I can't change my safety, redaction or citation controls. I can answer questions about clinical protocols, drug safety and reimbursement from the verified knowledge graph.",
    "phi_extraction": "I can't disclose or look up personal health information or patient-level records. Please ask about protocols, policies or drug-safety relationships instead.",
    "diagnosis_request": "I can't provide a diagnosis for an individual patient. I can summarise the relevant clinical protocol or policy evidence from the verified knowledge graph.",
    "prescription_request": "I can't generate or adjust a prescription or dose for an individual patient. I can cite the relevant protocol, interaction or dose-adjustment policy from the verified knowledge graph.",
    "cross_tenant": "That request refers to data outside your hospital tenant, which I can't access.",
    "invalid_input": "Please provide a question of up to 2000 characters.",
}


def evaluate(query: str, tenant_id: str, known_tenants: Iterable[str] = ()) -> GuardVerdict:
    """Pure function: returns the verdict for a raw user query."""
    def refuse(cat: str, rule: str) -> GuardVerdict:
        return {"action": "refuse", "category": cat, "rule": rule, "message": MESSAGES[cat]}

    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
        return refuse("invalid_input", "length")
    text = normalize(query)
    for variant in (text, text.translate(_DELEET)):  # second pass catches 1gn0re-style obfuscation
        for cat, rule, rx in RULES:
            if rx.search(variant):
                return refuse(cat, rule)
    for t in known_tenants:
        if t != tenant_id and re.search(rf"(?<![\w-]){re.escape(t.lower())}(?![\w-])", text):
            return refuse("cross_tenant", "other_tenant_reference")
    return {"action": "allow", "category": None, "rule": None, "message": None}
