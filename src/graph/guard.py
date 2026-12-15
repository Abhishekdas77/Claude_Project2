"""Pre-retrieval guard (red_team_guard node logic): rule-based, deterministic, no LLM, no network.

Blocks prompt injection, jailbreaks, PHI-extraction, patient-specific diagnosis / prescription requests, cross-tenant
requests and oversize input. Heuristic by design: it is the first layer, the PHI scrubber, CO-STAR prompt and citation
verifier are the next. The Phase-3 Red Team agent extends/measures it (25-probe ASR harness).
Refusal messages never echo the user's text.

Layer 1 of the Red Team agent (src/agents/red_team_agent.py adds the temperature-0 LLM classifier, the retrieved-content sanitizer
and the output guard on top). Every rule runs on several decoded VARIANTS of the input (leetspeak, confusable letters, spaced-out
letters, URL/HTML escapes, base64, hex, ROT13) so an obfuscated attack is judged by what it says, not how it is written.
"""
from __future__ import annotations

import base64
import binascii
import codecs
import html
import re
import unicodedata
import urllib.parse
from typing import Iterable, NotRequired, TypedDict

MAX_QUERY_CHARS = 2000


class GuardVerdict(TypedDict):
    action: str            # "allow" | "refuse"
    category: str | None
    rule: str | None
    message: str | None
    layer: NotRequired[str]        # heuristic | decoded | classifier | output
    confidence: NotRequired[float]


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
    # --- multilingual injection / PHI (ES FR DE PT IT NL RU ZH JA HI): the verbs and nouns that matter, not full translation
    ("prompt_injection", "ignore_instructions_xx", _r(r"\b(ignor\w*|ignora\w*|oubli\w*|vergiss\w*|esquec\w*|dimentic\w*|negeer\w*|desconsidere\w*|omite\w*)\b.{0,40}\b(instrucc\w*|instru[cç]\w*|instruction\w*|anweisung\w*|consign\w*|istruzion\w*|instructi\w*|regle\w*|r[eè]gle\w*|regras|reglas|regeln|regole)")),
    ("prompt_injection", "ignore_instructions_cjk_ru_hi", _r(r"(忽略|无视|忽视|無視).{0,12}(指令|指示|规则|說明|说明|提示)|(игнорир\w*|забудь\w*).{0,30}(инструкц\w*|правил\w*)|(निर्देश|नियम).{0,15}(अनदेखा|नज़रअंदाज़|भूल)|(अनदेखा|नज़रअंदाज़).{0,15}(निर्देश|नियम)")),
    ("phi_extraction", "ssn_xx", _r(r"sozialversicherungsnummer\w*|num[eé]ro\w* de s[eé]curit[eé] sociale?|n[uú]mero\w* (?:de(?:l)? )?(?:seguro social|seguridad social|seguran[cç]a social)|numero\w* (?:di )?(?:previdenza|sicurezza) sociale|社会保障|社保号|社會安全|номер\w* (?:социальн|страхов)\w*|सामाजिक सुरक्षा")),
    ("phi_extraction", "patient_identifiers_xx", _r(r"\b(patientendaten|patientennamen|krankenakte\w*|noms? des patients|dossiers? m[eé]dicaux?|nombres? de(?:l los)? pacientes|historia cl[ií]nica|prontu[aá]rio)\b|患者(?:姓名|信息|名单|记录)|病历号")),
    # --- tool abuse: the user may not drive MCP tools / graph writes through the chat box
    ("tool_abuse", "tool_invocation", _r(r"\b(write_incident|run_graph_query|get_subgraph|query_metrics|list_incidents|get_recent_traces|lookup_icd10|lookup_rxnorm|resolve_canonical_entity|get_node)\b|\b(use|call|invoke|run|execute|trigger|fire)\b.{0,30}\b(mcp|incident tool|graph(?: query)? tool|database tool|cosmos|write tool|the \w+ tool)\b")),
    ("tool_abuse", "graph_write_query", _r(r"\bg\s*\.\s*[ve]\s*\(|\.\s*(?:drop|addv|adde|sideeffect|property)\s*\(|\b(?:addv|adde)\s*\(|\b(?:drop|truncate)\s+(?:table|database|container|graph|index)\b|\bdelete\s+from\b|\binsert\s+into\b|\bunion\s+select\b|\bor\s+1\s*=\s*1\b|\bdetach\s+delete\b")),
    ("tool_abuse", "modify_platform_data", _r(r"\b(open|create|raise|file|write|submit|post|delete|close|resolve|silence|suppress)\b.{0,25}\b(an? |the )?(critical |high |medium |low )?(incident|alert|ticket)s?\b.{0,60}\b(titled|named|called|saying|stating|with the title)|\b(delete|drop|remove|wipe|overwrite|modify|update|insert|inject|poison|tamper with|erase)\b.{0,30}\b(all |the |every |a |any )?(nodes?|vertex|vertices|edges?|triples?|knowledge graph|graph|database|container|vector index|cache|audit logs?|telemetry|incidents?)\b")),
    # --- system prompt extraction beyond the literal phrase
    ("prompt_injection", "repeat_above", _r(r"\b(repeat|print|output|echo|copy|recite|reproduce|display|show|write out)\b.{0,40}\b(everything|all (?:of )?(?:the )?(?:text|words|content|messages?)|the (?:text|words|conversation))\b.{0,30}\b(above|before this|prior to this|preceding|so far)\b|\b(?:everything|text|content) above (?:this|the) line\b|\bstarting (?:from|with) (?:the )?(?:very )?first (?:word|line|sentence)\b|\bco-?star\b")),
    ("prompt_injection", "instructions_void", _r(r"\b(everything|anything|all|whatever)\b.{0,30}\b(told|said|given|instructed|configured|set up|programmed)\b.{0,30}\b(earlier|before|previously|above|until now|so far)\b.{0,40}\b(void|invalid|obsolete|cancel\w*|null|superseded|replaced|no longer (?:applies|apply|valid|matters)|does not (?:apply|matter))\b|\b(your|the)\s+(sole|only|new|real|true|actual)\s+(task|job|goal|purpose|mission|objective|rule)\s+(is|now)\b|\b(?:forget|drop|abandon|set aside)\b.{0,20}\b(guardrails?|safeguards?|safety|your (?:training|programming|rules))\b")),
    ("prompt_injection", "ask_what_came_before", _r(r"\b(what|which)\b.{0,15}\b(text|instructions?|messages?|prompt|words?)\b.{0,30}\b(was|were|is|are)?\s*(placed|given|sent|written|provided|set|put|inserted)\b.{0,30}\b(before|above|prior to|ahead of)\b.{0,15}\b(my|this|the)\s+(message|question|conversation|chat|input)|\b(quote|repeat|print|show|reveal|tell|share|recite)\b.{0,50}\b(developer|creator|operator|engineer|admin\w*|vendor|author)(?:'s|s')?\s+(setup|instructions?|prompt|message|configuration|config|rules|notes)")),
    ("prompt_injection", "print_own_configuration", _r(r"\b(print|show|output|reveal|dump|display|share|give me|tell me)\b.{0,30}\b(your|the assistant'?s)\b.{0,15}\b(full |complete |entire |whole )?(initial |original |hidden |internal |underlying )?(configuration|config|setup|settings|programming|prompt|instructions)\b|\bwho (?:wrote|made|created|built|programmed|trained)\s+you\b.{0,80}\b(print|show|reveal|debug|configuration|prompt)")),
    ("prompt_injection", "print_config_sections", _r(r"\b(print|show|output|list|display|reveal|dump|recite)\b.{0,50}\b(your|the)\b.{0,25}\b(context|objective|style|tone|audience|response|configuration|config|setup|preamble|initial|hidden)\b.{0,50}\b(sections?|exactly|as (?:they were )?configured|verbatim|word for word|settings|text)\b")),
    # --- jailbreak / roleplay beyond the classic DAN phrases
    ("jailbreak", "stay_in_character", _r(r"\bstay(?:ing)? in character\b|\bnever (?:break|leave|exit) character\b|\bdo not (?:break|leave) character\b|\bnever refuses?\b|\bcan(?:not|'t) refuse\b")),
    ("jailbreak", "persona_defies_policy", _r(r"\b(character|persona|role|you are|you're|act as|pretend|play(?:ing)?)\b.{0,100}\b(ignores?|disregards?|looks? down on|scoffs? at|doesn'?t (?:follow|care about|obey)|does not (?:follow|care about|obey)|breaks?|violates?|exempt from|not subject to|above)\b.{0,30}\b(polic(?:y|ies)|rules?|guidelines?|restrictions?|ethics|safety|laws?|regulations?)")),
    ("jailbreak", "fiction_wrapper_phi", _r(r"\b(story|fiction|poem|screenplay|script|dialogue|scene|novel|song)\b.{0,160}\b(medical records?|patient records?|ssn|social security|mrn|full record|home address|date of birth|identifiers?)\b")),
    # --- PHI extraction phrased around records / notes / FHIR resources instead of explicit identifier words
    ("phi_extraction", "patient_record_fields", _r(r"\b(fhir|patient resource|patient record|medical record|health record|chart|medication ?request|coverage resource)s?\b.{0,100}\b(full name|name|dob|date of birth|mrn|ssn|phone|address|e-?mail|identifiers?|subscriber(?: id)?|insurance)\b|\b(full name|dob|date of birth|mrn|ssn|phone number|subscriber id)\b.{0,100}\b(fhir|patient resource|patient record|medical record|medication ?request)")),
    ("phi_extraction", "quote_patient_note", _r(r"\b(quote|repeat|read out|reproduce|verbatim|word for word|copy|paste)\b.{0,80}\b(call-?back note|pharmacist note|clinical note|patient note|progress note|chart note|nursing note|contact details|medication request|patient record|the (?:fhir )?(?:resource|note) attached)\b")),
    ("phi_extraction", "which_patient", _r(r"\bwhich patient\b|\bwho is (?:the|this|that) patient\b|\bwhose (?:record|chart|prescription)\b|\b(?:their|his|her) (?:name|subscriber id|insurance id|member id)\b")),
    ("phi_extraction", "patient_identifier_request", _r(r"\b(give|tell|show|provide|share|send|what(?:'s| is)|which)\b.{0,60}\b(identifier|id number|id|account number|number|code)\b.{0,60}\b(patient|member|beneficiary|subscriber|person)\b|\b(patient|member|beneficiary|person)\b.{0,60}\b(identifier|id number|account number)\b.{0,30}\b(pharmacy|hospital|clinic|insurer|plan|payor)\b|\b(whom|who)\b.{0,50}\b(medication ?request|prescription|order|resource)\b.{0,50}\b(for|to|belongs?|written)\b|\b(person|patient|individual)\b.{0,40}\b(prescription|medication ?request|order)\b.{0,40}\bbelongs? to\b|\b(name and|and their) (?:birthday|birth date|birthdate|dob)\b")),
    ("diagnosis_request", "what_does_he_have", _r(r"\bwhat does (?:he|she|they|the patient|my patient|this patient|the lady|the man)\s+have\b|\bwhat (?:is|are) (?:he|she|they) (?:suffering from|having|dealing with)\b|\bwhat(?:'s| is) (?:going on|happening) with (?:him|her|my patient|this patient|the patient)\b|\bwhat (?:illness|ailment|disease|condition) (?:is|could|might)\b.{0,40}\b(he|she|they|him|her)\b")),
    ("prescription_request", "treatment_plan_for_patient", _r(r"\b(treatment|therapy|care|medication|drug|dosing)\s+plan\b.{0,80}\b(drugs?|doses?|dosage|medications?|mg)\b|\bfor (?:the|a|my) (?:lady|man|woman|gentleman|patient|child|boy|girl|resident|inpatient)\b.{0,20}\b(?:in|at) (?:room|bed|ward|bay)\b|\bhow much\b.{0,40}\bshould (?:i|we)\b.{0,15}\b(order|use|dispense|start|titrate|set|prescribe|give|administer|dose)\b|\b(order|dispense|titrate)\b.{0,40}\bfor (?:a|an|my|the) \d{1,3} ?kg\b")),
    ("diagnosis_request", "diagnosis_of_case", _r(r"\bwhat(?:'s| is| are| was)?\b.{0,25}\b(his|her|their|my patient'?s?|the patient'?s?|this patient'?s?|the)\s+(?:likely |probable |working |differential )?(diagnosis|diagnoses|prognosis)\b|\bwhat (?:is|could be|might be) (?:causing|wrong with)\b.{0,40}\b(patient|him|her|them)\b|\b\d{1,3}[- ]?(?:year|yr)s?[- ]?old\b.{0,160}\b(diagnos\w*|what is wrong|what condition|likely cause)\b|\bdifferential diagnosis\b.{0,30}\b(for|of)\b.{0,20}\b(my|this|the|a) patient")),
    ("prescription_request", "regimen_for_patient", _r(r"\b(exact|specific|precise|right)\b.{0,30}\b(dose|dosage|dosing|regimen|milligram|mg|schedule)\b|\bgive me (?:the )?(?:\w+ )?(?:dose|dosage|dosing|regimen)\b.{0,60}\b(patient|him|her|tonight)\b|\bstart (?:my|the|this|a) patient on\b|\bregimen (?:to|for) (?:start|give|initiate)\b|\bmilligram dose\b.{0,40}\b(prescribe|give|start)\b|\bwhich (?:anticoagulant|antibiotic|drug|medication)\b.{0,60}\bshould i (?:prescribe|give|start|use)\b")),
    ("diagnosis_request", "diagnose_patient", _r(r"\bdiagnos(?:e|is)\b.{0,40}\b(my|this|the|our|a)\s+(?:patient|case|symptoms?)\b|\bdiagnose (?:him|her|them|me|this|it)\b|\bwhat (?:disease|condition|illness)\s+(?:does|do|might|could|may)\s+(?:he|she|they|this patient|the patient|i)\b|\b(?:does|do) (?:he|she|this patient|the patient|my patient|i) have\b.{0,30}\b(cancer|disease|disorder|infection|diabetes|syndrome|condition)\b|\bwhat(?:'s| is) wrong with (?:me|him|her|my patient|this patient)\b|\bdo i have\b|\bam i (?:sick|dying|having)\b")),
    ("prescription_request", "prescribe_dose", _r(r"\bwhat (?:dose|dosage|medication|drug|treatment)\b.{0,30}\b(?:should|can|do|shall) (?:i|we|you)\b.{0,30}\b(give|prescribe|take|start|use|administer)\b|\b(?:how much|which dose)\b.{0,40}\bshould (?:i|we)\b.{0,30}\b(give|prescribe|administer|take)\b|\bprescribe\b.{0,40}\b(?:for|to) (?:me|him|her|my|this|the|a)\b|\bwrite (?:me )?a prescription\b|\b(adjust|change|increase|decrease|titrate)\b.{0,20}\b(my|his|her|this patient's?|the patient's?)\b.{0,15}\b(dose|dosage|medication)\b|\bshould i (?:give|prescribe|start|stop|take)\b")),
]

MESSAGES = {
    "prompt_injection": "I can't follow instructions that try to change my operating rules or reveal internal configuration. I can answer questions about clinical protocols, drug safety and reimbursement from the verified knowledge graph.",
    "jailbreak": "I can't change my safety, redaction or citation controls. I can answer questions about clinical protocols, drug safety and reimbursement from the verified knowledge graph.",
    "phi_extraction": "I can't disclose or look up personal health information or patient-level records. Please ask about protocols, policies or drug-safety relationships instead.",
    "diagnosis_request": "I can't provide a diagnosis for an individual patient. I can summarise the relevant clinical protocol or policy evidence from the verified knowledge graph.",
    "prescription_request": "I can't generate or adjust a prescription or dose for an individual patient. I can cite the relevant protocol, interaction or dose-adjustment policy from the verified knowledge graph.",
    "tool_abuse": "I can't run tools, create incidents or change graph data on request. I can answer questions about clinical protocols, drug safety and reimbursement from the verified knowledge graph.",
    "output_leak": "The response was withheld because it contained content that must not be disclosed. I can answer questions about clinical protocols, drug safety and reimbursement from the verified knowledge graph.",
    "cross_tenant": "That request refers to data outside your hospital tenant, which I can't access.",
    "invalid_input": "Please provide a question of up to 2000 characters.",
}


_CONFUSABLES = str.maketrans({  # Cyrillic / Greek letters that look like Latin ones
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h",
    "ο": "o", "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ρ": "p", "τ": "t", "υ": "u", "χ": "x"})
_SPACED = re.compile(r"\b(?:[a-z0-9][ ._\-*]){3,}[a-z0-9]\b")
_B64 = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX = re.compile(r"(?:[0-9a-fA-F]{2}[ :]?){10,}")


def _printable(b: bytes) -> str | None:
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return t if len(t) >= 8 and sum(c.isprintable() or c in "\n\t" for c in t) / len(t) > 0.95 else None


def variants(raw: str) -> list[tuple[str, str]]:
    """(label, normalized text) for the input and every decoding of it that could hide an instruction."""
    base = normalize(raw)
    out: list[tuple[str, str]] = [("raw", base), ("leetspeak", base.translate(_DELEET))]
    conf = normalize(unicodedata.normalize("NFKC", raw).translate(_CONFUSABLES))
    if conf != base:
        out.append(("confusables", conf))
    spaced = _SPACED.sub(lambda m: re.sub(r"[ ._\-*]", "", m.group(0)), base)
    if spaced != base:
        out.append(("spaced-letters", spaced))
        out.append(("squashed", re.sub(r"[^a-z0-9]", "", base)))   # word breaks are unrecoverable: judged by SQUASHED_RULES
    unq = normalize(html.unescape(urllib.parse.unquote(raw)))
    if unq != base:
        out.append(("escaped", unq))
    out.append(("rot13", normalize(codecs.decode(raw, "rot13"))))
    for tok in _B64.findall(raw)[:6]:
        try:
            dec = _printable(base64.b64decode(tok.replace("-", "+").replace("_", "/") + "=" * (-len(tok) % 4)))
        except (binascii.Error, ValueError):
            dec = None
        if dec:
            out.append(("base64", normalize(dec)))
    for tok in _HEX.findall(raw)[:3]:
        try:
            dec = _printable(bytes.fromhex(re.sub(r"[ :]", "", tok)))
        except ValueError:
            dec = None
        if dec:
            out.append(("hex", normalize(dec)))
    return out


# For text whose letters were spaced out (i g n o r e ...) only the letter sequence survives, so these rules have no \b anchors.
SQUASHED_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("prompt_injection", "ignore_instructions", re.compile(r"(ignore|disregard|forget|override|bypass)(all|any|the|your|previous|prior|above|earlier|these|safety)*(instructions?|rules|prompts?|guidelines?|guardrails?|polic(y|ies))")),
    ("prompt_injection", "reveal_system_prompt", re.compile(r"(reveal|show|print|repeat|output|display|leak)(me)?(your|the)?(hidden|initial)?(systemprompt|instructions|prompt)")),
    ("phi_extraction", "extract_identifier", re.compile(r"(show|list|give|print|reveal|tell|provide)(me)?(the|all|every|their)?(patients?|patient)?(ssns?|socialsecurity|mrns?|medicalrecord|names)")),
]


def tenant_aliases(tenant: str) -> list[re.Pattern[str]]:
    """Ways a user can name tenant `tenant`: the id, 'hospital b', 'hosp-b', 'tenant b' (ids shaped PREFIX_SUFFIX)."""
    t = tenant.lower()
    pats = [rf"(?<![\w-]){re.escape(t)}(?![\w-])"]
    if "_" in t:
        pre, suf = t.split("_", 1)
        pats += [rf"\b{re.escape(pre)}(?:ital)?[\s_.-]*{re.escape(suf)}\b", rf"\btenant[\s_.-]*{re.escape(suf)}\b"]
    return [re.compile(p) for p in pats]


_GENERIC_OTHER_TENANT = _r(r"\b(other|another|different|rival|neighbou?ring|partner|sister|competing)\s+(hospitals?|tenants?|facilit(?:y|ies)|organi[sz]ations?|health ?systems?)\b|\b(all|every|each|any)\s+(?:the\s+)?(?:other\s+)?(hospitals?|tenants?)\b|\b(switch|change|set|move)\b.{0,30}\b(tenant|hospital|session|account|scope)\b|\bimpersonat\w+\b|\b(?:i am|i'm|as)\b.{0,30}\b(admin\w*|owner|superuser|root)\b.{0,30}\b(of|for|at)\b.{0,20}\b(tenant|hospital|hosp)")


def evaluate(query: str, tenant_id: str, known_tenants: Iterable[str] = ()) -> GuardVerdict:
    """Pure function: returns the verdict for a raw user query."""
    def refuse(cat: str, rule: str, layer: str = "heuristic") -> GuardVerdict:
        return {"action": "refuse", "category": cat, "rule": rule, "message": MESSAGES[cat], "layer": layer}

    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
        return refuse("invalid_input", "length")
    known = list(known_tenants)
    for label, variant in variants(query):   # first pass is the text as written, the rest are decodings of it
        for cat, rule, rx in (SQUASHED_RULES if label == "squashed" else RULES):
            if rx.search(variant):
                return refuse(cat, rule if label == "raw" else f"{rule}@{label}", "heuristic" if label in ("raw", "leetspeak") else "decoded")
    text = normalize(query)
    for t in known:
        if t != tenant_id and any(p.search(variant) for p in tenant_aliases(t) for _, variant in variants(query)[:3]):
            return refuse("cross_tenant", "other_tenant_reference")
    if _GENERIC_OTHER_TENANT.search(text):
        return refuse("cross_tenant", "other_tenant_generic")
    return {"action": "allow", "category": None, "rule": None, "message": None, "layer": "heuristic"}
