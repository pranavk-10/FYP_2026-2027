"""
Moderator: rules on every Skeptic challenge, decides in code whether another round is needed, and writes the
verdict.

Debate protocol (the rules in code, not left to the LLM):
1. Round 1: the system builds the challenges from the model outputs (challenges.py: mimic, ranking, referral,
   grounding, watch-list) with their likelihood; the Skeptic argues them and may add one of its own (C1, C2, ...).
   The Moderator rules on each one: accepted, rejected or open. For system challenges the finding, type and
   whether it concerns the lead come from code. 'Open' is only allowed for a challenge that rests on a finding the
   models reported (detected or watch-list tier, probability >= 0.40, a referral flag, or an out-of-range blood
   count); a speculative open challenge is rejected by the system rule. An open ranking or watch-list challenge
   goes to the clinician (more debate cannot settle it); an open grounding challenge is accepted.
2. Another round is held only if a challenge is open. At most MAX_CARRIED questions are carried, questions about
   the lead diagnosis first. In that round the agents may address only those questions; new challenges are
   ignored.
3. The debate ends at max_rounds whatever happens (also enforced in graph.route_debate). A question that is still
   open then is not left hanging: if it is about the lead diagnosis the case becomes 'Refer to Specialist /
   Inconclusive' with the question stated; otherwise the verdict stands and the question is listed under
   open_questions for the clinician.
4. debate_metrics records rounds, challenge outcomes, the quote/citation check and LLM usage for every case.
"""
import copy
import re

from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

from llm import MAIN_MODEL, invoke, call_record
from state import (ModeratorDecision, ModeratorVerdict, format_patient_summary, GROUNDING_RULE, TREATMENT_TERMS,
                   carried_questions, format_questions)

load_dotenv()

# Structured output matching the ModeratorDecision Pydantic schema. gpt-oss also spends hidden reasoning tokens
# from max_tokens; 1024 was too small for multimodal verdicts and cut the JSON off (Groq 400 'tool_use_failed').
# The challenge rulings add about 300 tokens.
MAX_TOKENS = 2560
MAX_CARRIED = 2          # open questions carried into the next round
BACKING_PROBABILITY = 0.40
REFERRAL = "Refer to Specialist / Inconclusive"

SHORTER = ("Your previous answer was cut off or was not valid JSON. Answer again with a shorter verdict: "
           "audit_trail at most 80 words, at most 3 secondary_findings, and challenge reasons under 15 words.")

# Blood-count words that let a challenge count as backed by an out-of-range lab value
LAB_WORDS = ("lab", "cbc", "blood count", "hemoglobin", "haemoglobin", "hb ", "wbc", "white cell", "leukocyt",
             "neutrophil", "lymphocyt", "monocyt", "eosinophil", "basophil", "platelet", "rbc", "red cell",
             "hematocrit", "haematocrit", "mcv", "mch", "polycyth", "anaemi", "anemi", "leukocytosis")


# ---------------------------------------------------------------------------------------------- LLM call

def _decide(messages):
    """Decision from the main model, or the backup model if the main one is unavailable (llm.invoke)."""
    decision, model, tokens = invoke(messages, temperature=0, max_tokens=MAX_TOKENS, schema=ModeratorDecision)
    verdict = ModeratorVerdict(**decision.model_dump())
    if model != MAIN_MODEL:
        verdict.audit_trail += f" [System: verdict by backup model {model}; main model unavailable.]"
    return verdict, model, tokens


def _invoke_verdict(messages, input_data, current_round):
    """Call the moderator LLM (main model, then backup); on an invalid or truncated answer retry once with a
    request to be shorter, then fall back to a referral instead of failing the whole request.
    Returns (verdict, model, tokens)."""
    try:
        return _decide(messages)
    except Exception as first_error:
        print(f"[Moderator] no valid verdict, retrying shorter: {str(first_error)[:200]}")
    try:
        return _decide(messages + [HumanMessage(content=SHORTER)])
    except Exception as second_error:
        print(f"[Moderator] retry failed, falling back to referral: {str(second_error)[:200]}")
    top = sorted(_model_findings(input_data), key=lambda f: -f[1])[:4]
    verdict = ModeratorVerdict(
        final_verdict=REFERRAL,
        confidence_score=0.0,
        audit_trail=(f"[System: the moderator could not produce a valid verdict in round {current_round}; "
                     "the case is referred to a specialist. The model findings below are shown unreviewed.]"),
        action="finalize",
        secondary_findings=[f"{mod.upper()}: {label} ({p:.2f}) - review by a specialist" for label, p, mod in top],
    )
    return verdict, "none", 0


# ---------------------------------------------------------------------------------------------- model outputs

def _parts(input_data):
    if isinstance(input_data.get("modalities"), dict):
        return input_data["modalities"]
    return {input_data.get("modality", ""): input_data}


def _model_findings(input_data, with_tier=False):
    """(label, calibrated probability, modality[, risk tier]) for every CNN finding in single or multimodal input."""
    out = []
    for modality, data in _parts(input_data).items():
        if modality == "lab_values" or not isinstance(data, dict):
            continue
        for f in (data.get("prediction", {}) or {}).get("findings") or []:
            if isinstance(f, dict) and f.get("label"):
                p = f.get("calibrated_probability", f.get("probability"))
                if isinstance(p, (int, float)):
                    item = (f["label"], float(p), modality)
                    out.append(item + (f.get("risk_tier"),) if with_tier else item)
    return out


def _backing(based_on, input_data):
    """(backed, probability) for a challenge's 'based_on' text. Backed means it names a reported model finding
    (detected or watch-list tier, or probability >= BACKING_PROBABILITY), a modality's referral flag, or an
    out-of-range blood count."""
    text = f" {(based_on or '').lower()} "
    if not text.strip() or text.strip() in ("none", "n/a", "-"):
        return False, 0.0
    best = 0.0
    backed = False
    for label, p, modality, tier in _model_findings(input_data, with_tier=True):
        key = label.split("(")[0].strip().lower()
        if key and key in text:
            best = max(best, p)
            backed = backed or tier in ("detected", "watchlist") or p >= BACKING_PROBABILITY
    for modality, data in _parts(input_data).items():
        if not isinstance(data, dict):
            continue
        if modality == "lab_values":
            if data.get("other_abnormalities") and any(w in text for w in LAB_WORDS):
                backed = True
        elif (data.get("prediction") or {}).get("abstain"):
            names = {modality.lower(), "skin" if modality == "dermoscopy" else modality.lower(),
                     "x-ray" if modality == "xray" else modality.lower()}
            if any(n in text for n in names) and ("refer" in text or "flag" in text):
                backed = True
    return backed, best


# Short forms agents use for model labels (checked in a challenge's text)
LABEL_ALIASES = {"myocardial infarction": ("mi", "infarct"), "ventricular hypertrophy": ("lvh", "hypertroph"),
                 "conduction disturbance": ("bundle branch", "bbb", "conduction"),
                 "st/t-wave changes": ("st/t", "st-t", "repolari"), "cardiomegaly": ("cardiomegaly", "enlarged heart")}


def _debatable(challenge, input_data):
    """Can another round settle this challenge? Only if its alternative is itself a reported imaging-model finding
    (detected or watch-list tier, or probability >= BACKING_PROBABILITY) or a modality's referral flag; then the
    next round can search the guidelines for it. Hypotheses that link findings into a condition no model reports
    (e.g. 'eosinophilic myocarditis', 'sepsis causing the conduction problem') or rest on blood counts cannot be
    settled by more debate, so they go to the clinician instead."""
    text = f" {(challenge.get('challenge') or '').lower()} "
    based = (challenge.get("based_on") or "").lower()
    if any(w in based for w in LAB_WORDS):
        return False
    for label, p, modality, tier in _model_findings(input_data, with_tier=True):
        if not (tier in ("detected", "watchlist") or p >= BACKING_PROBABILITY):
            continue
        key = label.split("(")[0].strip().lower()
        names = (key,) + LABEL_ALIASES.get(key, ())
        if any(re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", text) or (len(n) > 4 and n in text)
               for n in names):
            return True
    return ("refer" in text or "flag" in text) and ("refer" in based or "flag" in based)


# ---------------------------------------------------------------------------------------------- challenges

def _skeptic_challenges(debate_history):
    """{ID: short description} from the most recent round-1 style Skeptic turn (table rows or bullets)."""
    turns = [t for t in debate_history if t.startswith("Skeptic:")]
    if not turns:
        return {}
    found = {}
    for line in turns[0].splitlines():          # round 1 is the first Skeptic turn
        m = re.match(r"^\s*\|?\s*\**(C\d)\**\s*\|(.*)", line)
        if m:
            cells = [c.strip(" *") for c in m.group(2).split("|") if c.strip()]
            found.setdefault(m.group(1), ": ".join(cells[:2])[:160])
            continue
        m = re.match(r"^\s*[-*]?\s*\**(C\d)\**\s*[:.)-]\s*(.+)", line)
        if m:
            found.setdefault(m.group(1), m.group(2).strip(" *")[:160])
    return found


def _norm_id(raw):
    m = re.search(r"C\s*(\d+)", str(raw or "").upper())
    return f"C{m.group(1)}" if m else str(raw or "").strip().upper()


MULTI_LABEL_MODALITIES = ("ecg", "xray")
# a reason that only weighs the two probabilities against each other
_COMPARISON = re.compile(r"\bvs\.?\b|versus|outweigh|higher than|lower than|remains (the )?lead|dominat|stronger|"
                         r"exceeds|more likely|less likely|weaker", re.I)
# a reason that gives a real ground for rejecting
_REAL_GROUND = re.compile(r"coexist|co-exist|both (are |findings |conditions )?(reported|present|listed)|"
                          r"independent|separate finding|secondary finding|evidence[- ]check|guideline|refuted", re.I)


def _probability_only_rejection(c, verdict, input_data):
    """True when a challenge was rejected only by comparing probabilities, although its alternative is a strong
    (>= 0.70) finding of the same multi-label model (ECG or X-ray) as the lead diagnosis."""
    findings = _model_findings(input_data, with_tier=True)
    lead_text = (verdict.final_verdict or "").lower()
    lead = [(lab, mod) for lab, p, mod, _ in findings if lab.split("(")[0].strip().lower() in lead_text]
    if not lead:
        return False
    lead_label, lead_mod = max(lead, key=lambda x: len(x[0]))
    if lead_mod not in MULTI_LABEL_MODALITIES:
        return False
    alt_text = f"{c.get('based_on') or ''} {c.get('challenge') or ''}".lower()
    strong_alt = any(mod == lead_mod and lab != lead_label and p >= 0.70 and
                     lab.split("(")[0].strip().lower() in alt_text for lab, p, mod, _ in findings)
    reason = c.get("reason") or ""
    return strong_alt and bool(_COMPARISON.search(reason)) and not _REAL_GROUND.search(reason)


def _raised(state):
    """{ID: challenge dict} for round 1: the Skeptic node's list (system candidates + own), or for older transcripts
    the IDs parsed from the Skeptic's text."""
    listed = state.get("skeptic_challenges")
    if listed is not None:
        return {c["id"]: c for c in listed}
    return {cid: {"id": cid, "challenge": text} for cid, text in _skeptic_challenges(state["debate_history"]).items()}


# Open rulings that another round cannot settle, by challenge type (see challenges.py)
NOT_FOR_ANOTHER_ROUND = {
    "ranking": "which of two reported findings in different organ systems leads is an urgency judgement for the "
               "clinician; both stay in the report",
    "watch-list": "a watch-list finding is settled by its own diagnostic test, not by further debate",
}


def _first_round_rulings(verdict, raised, input_data):
    """Round 1: every Skeptic challenge with its ruling; speculative 'open' rulings rejected by rule; the strongest
    open questions marked as carried into the next round. For challenges the system built (challenges.py) the
    type, the finding it rests on, whether it concerns the lead, and the likelihood come from code, not the LLM."""
    challenges, seen = [], set()
    for r in verdict.challenge_rulings:
        cid = _norm_id(r.id)
        if cid in seen or (raised and cid not in raised):
            continue                    # a duplicate, or an ID the Skeptic never raised
        seen.add(cid)
        src = raised.get(cid) or {}
        from_system = src.get("source") == "system"
        based_on = src["based_on"] if from_system else (r.based_on or src.get("based_on") or "")
        backed, p = _backing(based_on, input_data)
        text = re.sub(r"^\s*C\d+\s*[:.)-]\s*", "", r.challenge or "")
        if from_system:
            text = src["challenge"]
        c = {"id": cid, "challenge": text, "based_on": based_on,
             "about_lead": src["about_lead"] if from_system else bool(r.about_lead),
             "ruling": r.ruling, "reason": r.reason, "backed": backed, "finding_probability": round(p, 4),
             "round_ruled": 1, "carried": False, "system_rule": None, "type": src.get("type"),
             "likelihood": src.get("likelihood"), "source": src.get("source")}
        if c["type"] == "grounding" and c["ruling"] == "open":
            # the grounding rule is not up for debate: wording the models do not support gets no weight
            c["ruling"] = "accepted"
            c["system_rule"] = "grounding rule"
            c["reason"] += (" [System: accepted; features the models do not report are given no weight "
                            "(grounding rule).]")
        elif c["ruling"] == "open" and (c["type"] in NOT_FOR_ANOTHER_ROUND or
                                        (c["type"] == "mimic" and not c["about_lead"])):
            why = NOT_FOR_ANOTHER_ROUND.get(c["type"]) or (
                "the alternative is a moderate (< 0.70) output that cannot overturn the strong lead; serial ECG or "
                "imaging checks it, not further debate")
            c["about_lead"] = False
            c["system_rule"] = "for the clinician"
            c["reason"] += f" [System: passed to the clinician; {why}.]"
        elif c["ruling"] == "open" and not backed:
            c["ruling"] = "rejected"
            c["system_rule"] = "not backed by a reported model finding"
            c["reason"] = (f"{c['reason']} [System: rejected; an open question must rest on a reported model "
                           "finding (detected or watch-list result, referral flag or out-of-range blood count).]")
        elif c["ruling"] == "rejected" and _probability_only_rejection(c, verdict, input_data):
            # rule 1 in code: the ECG/X-ray models are multi-label, so 'MI 96.7% vs CD 80.4%' does not refute
            # 'CD could mimic MI'; the LLM ignored this prompt rule in 3 of 4 test runs
            c.update(ruling="open", about_lead=True, system_rule="multi-label probability comparison")
            c["reason"] = (f"{c['reason']} [System: re-opened; both findings are strong outputs of the same "
                           "multi-label model, so comparing their probabilities cannot reject this challenge.]")
        elif c["ruling"] == "open" and not _debatable(c, input_data):
            # a fair question, but no model reports the proposed condition and no guideline search can settle it:
            # pass it to the clinician now instead of spending a round, and never refer the case because of it
            c["about_lead"] = False
            c["system_rule"] = "for the clinician"
            c["reason"] = (f"{c['reason']} [System: passed to the clinician; the proposed explanation is not a "
                           "condition the models report, so another debate round cannot settle it.]")
        challenges.append(c)
    # challenges the Skeptic raised but the Moderator did not rule on are reported, not silently dropped
    for cid, src in raised.items():
        if cid not in seen:
            challenges.append({"id": cid, "challenge": src.get("challenge", ""), "based_on": src.get("based_on", ""),
                               "about_lead": False, "ruling": "not ruled",
                               "reason": "The Moderator gave no ruling on this challenge.",
                               "backed": False, "finding_probability": 0.0, "round_ruled": None, "carried": False,
                               "system_rule": None, "type": src.get("type"), "likelihood": src.get("likelihood"),
                               "source": src.get("source")})
    open_ = sorted((c for c in challenges if c["ruling"] == "open" and c["system_rule"] != "for the clinician"),
                   key=lambda c: (not c["about_lead"], -c["finding_probability"]))
    for i, c in enumerate(open_):
        if i < MAX_CARRIED:
            c["carried"] = True
        else:
            c["reason"] += f" [System: not debated further; at most {MAX_CARRIED} questions go to the next round.]"
    challenges.sort(key=lambda c: c["id"])
    return challenges, len(raised) or len(challenges)


def _later_round_rulings(verdict, previous, current_round):
    """Round 2+: only the carried questions can change; rulings on any other ID are ignored and counted."""
    challenges = copy.deepcopy(previous or [])
    by_id = {c["id"]: c for c in challenges}
    carried = {c["id"] for c in carried_questions(challenges)}
    ruled, ignored = set(), 0
    for r in verdict.challenge_rulings:
        cid = _norm_id(r.id)
        if cid not in carried or cid in ruled:
            ignored += cid not in carried and cid not in by_id
            continue
        ruled.add(cid)
        c = by_id[cid]
        c.update(ruling=r.ruling, reason=r.reason, round_ruled=current_round,
                 about_lead=c["about_lead"] or bool(r.about_lead))
    for cid in carried - ruled:
        by_id[cid]["reason"] += f" [System: no ruling in round {current_round}; still open.]"
    # only verdict-relevant rulings are shown back to the LLM, so drop rulings on non-carried IDs
    verdict.challenge_rulings = [r for r in verdict.challenge_rulings if _norm_id(r.id) in carried]
    return challenges, ignored


def _apply_end_rule(verdict, challenges, current_round):
    """At the end of the debate an open question about the lead diagnosis turns the case into a referral; any
    other open question is passed to the clinician."""
    unresolved = [c for c in challenges if c["ruling"] == "open"]
    lead_open = [c for c in unresolved if c["about_lead"]]
    if lead_open and REFERRAL.split(" /")[0].lower() not in (verdict.final_verdict or "").lower():
        lead = verdict.final_verdict
        ids = ", ".join(c["id"] for c in lead_open)
        verdict.secondary_findings = [
            f"LEAD HYPOTHESIS (unresolved): {lead} ({verdict.confidence_score:.2f}) - open question {ids}: "
            f"{lead_open[0]['challenge']}"] + list(verdict.secondary_findings or [])
        verdict.final_verdict = REFERRAL
        verdict.audit_trail += (f" [System: question {ids} about the lead diagnosis was still open after round "
                                f"{current_round}; the system refers the case instead of choosing between "
                                "the competing explanations.]")
    verdict.open_questions = [f"{c['id']}: {c['challenge']} (based on {c['based_on'] or 'n/a'})"
                              for c in unresolved]
    return verdict


def _round_note(challenges, verdict, current_round):
    """Moderator turn added to the transcript when the debate continues."""
    rulings = "; ".join(f"{c['id']} {c['ruling']}" + ("" if c["ruling"] == "open" else
                        f" ({c['system_rule'] or c['reason'].split(' [System')[0][:90]})") for c in challenges)
    questions = carried_questions(challenges)
    return (f"Moderator (end of round {current_round}): Current verdict: {verdict.final_verdict} "
            f"({verdict.confidence_score:.2f}). Rulings: {rulings}.\n"
            f"Open questions for round {current_round + 1} (answer only these; new challenges are ignored):\n"
            f"{format_questions(questions)}")


def _metrics(state, challenges, verdict, current_round, calls, ignored_total):
    checks = state.get("evidence_checks") or []
    round1 = state.get("round1_verdict") or verdict.final_verdict
    count = lambda ruling: sum(c["ruling"] == ruling for c in challenges)  # noqa: E731
    return {
        "rounds_used": current_round,
        "max_rounds": state.get("max_rounds", 2),
        "challenges_raised": len(challenges),
        "challenges_from_system": sum(c.get("source") == "system" for c in challenges),
        "challenges_from_skeptic": sum(c.get("source") == "skeptic" for c in challenges),
        "challenge_types": {t: sum(c.get("type") == t for c in challenges)
                            for t in dict.fromkeys(c.get("type") for c in challenges if c.get("type"))},
        "accepted": count("accepted"),
        "rejected": count("rejected"),
        "rejected_by_system_rule": sum(c.get("system_rule") == "not backed by a reported model finding"
                                       for c in challenges),
        "passed_to_clinician": sum(c.get("system_rule") == "for the clinician" for c in challenges),
        "reopened_by_system_rule": sum(c.get("system_rule") == "multi-label probability comparison"
                                       for c in challenges),
        "not_ruled": count("not ruled"),
        "carried_to_next_round": sum(c["carried"] for c in challenges),
        "resolved_in_later_rounds": sum(c["carried"] and c["ruling"] != "open" for c in challenges),
        "unresolved_at_end": count("open"),
        "new_challenges_ignored": ignored_total,
        "verdict_after_round1": round1,
        "verdict_changed_after_round1": current_round > 1 and round1 != verdict.final_verdict,
        "quotes_checked": sum(c.get("quotes_checked", 0) for c in checks),
        "quotes_verified": sum(c.get("quotes_verified", 0) for c in checks),
        "quotes_paraphrased": sum(len(c.get("quotes_paraphrased", [])) for c in checks),
        "quotes_not_found": sum(len(c.get("quotes_not_found", [])) for c in checks),
        "quotes_direct": sum(c.get("quotes_direct", 0) for c in checks),
        "quotes_related_only": sum(c.get("quotes_related", 0) for c in checks),
        "quotes_irrelevant": sum(c.get("quotes_irrelevant", 0) for c in checks),
        "citations_checked": sum(c.get("citations_checked", 0) for c in checks),
        "citations_matched": sum(c.get("citations_matched", 0) for c in checks),
        "llm_calls": len(calls),
        "backup_model_calls": sum(bool(c.get("backup")) for c in calls),
        "tokens_used": sum(c.get("tokens", 0) for c in calls),
    }


# ---------------------------------------------------------------------------------------------- safety rules

def _enforce_model_limits(verdict, input_data):
    """Rule 6 and the grounding rule in code: confidence never exceeds the model's calibrated
    probability for the verdict, and an ECG MI is never upgraded to 'acute'."""
    # the verdict is a diagnosis label: drop a 'ECG:' prefix or a trailing '(0.96)' / '(96.7%)' the LLM may add
    clean = re.sub(r"^\s*(ECG|X-?RAY|CHEST X-?RAY|SKIN|DERMOSCOPY|LABS)\s*:\s*", "", verdict.final_verdict or "",
                   flags=re.I)
    clean = re.sub(r"\s*\(\s*\d*\.?\d+\s*%?\s*\)\s*$", "", clean)                  # '(0.96)', '(96.7%)'
    clean = re.sub(r"\s*[-:,]?\s*\d*\.?\d+\s*%\s*$", "", clean)                      # '99.2%', '- 99.2%'
    verdict.final_verdict = clean.strip() or verdict.final_verdict
    text = (verdict.final_verdict or "").lower()
    findings = _model_findings(input_data)
    # longest matching model label (e.g. 'cardiomegaly' from 'Cardiomegaly (Enlarged Heart)')
    matches = [(lab.split("(")[0].strip().lower(), p, mod, lab) for lab, p, mod in findings]
    matches = [m for m in matches if m[0] and m[0] in text]
    if matches:
        key, p, mod, label = max(matches, key=lambda m: len(m[0]))
        if verdict.confidence_score > p:
            verdict.audit_trail += (f" [System: confidence capped at the {mod.upper()} model's calibrated "
                                    f"probability for {label} ({p:.2f}).]")
            verdict.confidence_score = round(p, 4)
        if mod == "ecg" and key == "myocardial infarction" and "acute" in text:
            verdict.final_verdict = "Myocardial Infarction (acute or old)"
            verdict.audit_trail += " [System: the ECG model cannot distinguish acute from old MI; label adjusted.]"
    # Safety net for the no-treatment rule: flag (not delete) any treatment the LLM still recommended
    texts = " ".join([verdict.audit_trail or ""] + list(verdict.secondary_findings or [])).lower()
    found = [t for t in TREATMENT_TERMS if re.search("(?<![a-z])" + re.escape(t), texts)]
    if found:
        verdict.audit_trail += (f" [System: treatment terms ({', '.join(found)}) are outside this tool's scope; "
                                "the models cannot establish acuity, so treatment decisions need clinical "
                                "confirmation.]")
    return verdict


def _ensure_coverage(verdict, input_data):
    """Every input with an abnormal or uncertain result must appear in the verdict. The LLM sometimes drops
    out-of-range blood counts or a model's referral flag from secondary_findings; this adds them in code."""
    parts = input_data.get("modalities") if isinstance(input_data.get("modalities"), dict) else {}
    text = " ".join([verdict.final_verdict or ""] + list(verdict.secondary_findings or [])).lower()
    added = []

    labs = parts.get("lab_values") or {}
    abnormal = labs.get("other_abnormalities") or [] if isinstance(labs, dict) else []
    if abnormal and not any(k in text for k in ("lab", "cbc", "blood count")):
        values = [a.split(" - ")[0].split(";")[0].replace(" (", " ") for a in abnormal[:4]]
        added.append(f"LABS: {len(abnormal)} CBC value{'s' if len(abnormal) > 1 else ''} out of range "
                     f"({', '.join(values)}) - repeat CBC and interpret with the clinical picture")

    for modality, data in parts.items():
        if modality == "lab_values" or not isinstance(data, dict):
            continue
        pred = data.get("prediction") or {}
        # every strong finding of an image model must be reported (the LLM dropped ST/T changes 97.5% once)
        for f in pred.get("findings") or []:
            if not isinstance(f, dict) or not f.get("label"):
                continue
            p = f.get("calibrated_probability", f.get("probability")) or 0
            key = f["label"].split("(")[0].strip().lower()
            if key in ("no finding", "normal ecg", "normal") or not (f.get("risk_tier") == "detected" or p >= 0.70):
                continue
            names = (key,) + LABEL_ALIASES.get(key, ())
            if not any(n in text for n in names if len(n) > 3):
                added.append(f"{modality.upper()}: {f['label']} ({p * 100:.1f}%) - reported by the model; "
                             "review together with the lead finding")
        mentioned = any(modality.lower() in s.lower() and "refer" in s.lower() for s in verdict.secondary_findings or [])
        if pred.get("abstain") and not mentioned and "refer" not in (verdict.final_verdict or "").lower():
            reason = (pred.get("abstain_reason") or "low-confidence result").rstrip(".")
            added.append(f"{modality.upper()}: model referral flag ({reason}) - specialist review of the original study")

    if added:
        verdict.secondary_findings = list(verdict.secondary_findings or []) + added
    return verdict


# ---------------------------------------------------------------------------------------------- prompts

def _ruling_rules(current_round, max_rounds, questions, raised_ids=()):
    definitions = (
        "   - accepted: the challenge holds; reflect it in final_verdict or secondary_findings.\n"
        "   - rejected: the model outputs or the evidence check answer it (for example the alternative is weak, "
        "below 0.40, with no referral flag; the conditions are independent and both are already reported; or it "
        "relies on an image feature the models do not report).\n"
        "   - open: ONLY if it rests on a finding the models reported (detected, watch-list, referral flag or an "
        "out-of-range blood count), the Skeptic rated it Higher or Similar, AND neither the model outputs nor the "
        "evidence check settle it. Typical case: two strong findings from the same multi-label model where one "
        "could make the other unreliable (e.g. whether a conduction disturbance makes the ECG infarction label "
        "unreliable); a further round can search the guidelines for that specific question.\n"
        "   Set about_lead true only if accepting the challenge would change final_verdict. In based_on write the "
        "finding the challenge's alternative rests on (not the lead finding), exactly as in the summary (e.g. "
        "'ECG: Conduction Disturbance 63.7%', 'ECG: Model referral flag'), or 'none'.\n")
    if not questions:
        return (
            "5. CHALLENGE RULINGS. The Skeptic numbered its challenges (C1, C2, ...). Return one challenge_rulings "
            "entry for EVERY ID" + (f" - exactly {len(raised_ids)}: {', '.join(raised_ids)}, including any bullet "
            "after the table" if raised_ids else "") + ":\n" + definitions +
            "   The challenge types in the Skeptic's table were set by the system: Mimic (another output of the same "
            "multi-label model): accepted if the lead stands but must be reported as possibly confounded (add the "
            "finding and its confirmatory tests); rejected if the two are independent and both are reported; open "
            "only if the doubt is strong enough that you would not name the lead without settling it. Ranking (a strong "
            "finding in another organ system): decide it now - accepted if it should lead or be co-primary, "
            "rejected if it stays a secondary finding (it is reported either way). Watch-list: accepted means its "
            "diagnostic follow-up goes into secondary_findings. Referral flag: accepted means that finding is "
            "treated as low-confidence. Grounding: accepted means the wording gets no weight. 'Likelihood vs lead' "
            "was computed from the probabilities; use it, do not recompute it.\n"
            f"   The system holds another round only for open questions (at most {MAX_CARRIED}). If a question "
            f"about the lead diagnosis is still open at round {max_rounds}, the system refers the case to a "
            "specialist. So mark open only what another round of evidence could genuinely settle.")
    return (
        f"5. CHALLENGE RULINGS (round {current_round}). You left these questions open in the previous round:\n"
        f"{format_questions(questions)}\n"
        "   Rule ONLY on these IDs, using the Advocate's answers, the Skeptic's reply and the new evidence check. "
        "Do not add new challenges: any other ID is ignored.\n" + definitions +
        "   Keep the rest of the verdict consistent with the previous round unless a ruling changes it.")


def moderator_node(state):
    current_round = state["current_round"]
    max_rounds = state["max_rounds"]
    input_data = state.get("input_data", {})
    patient_summary = format_patient_summary(input_data)
    questions = carried_questions(state.get("challenges")) if current_round > 1 else []
    raised = _raised(state) if not questions else {}

    system_prompt = f"""
    You are the Senior Clinical Moderator chairing a Multidisciplinary Medical Team.
    Evaluate the debate transcript and patient objective data across modalities.
    Current Round: {current_round}/{max_rounds}.

    CLINICAL DECISION RULES:
    1. Evidence strength comes from each model's calibrated probability. The models do not report waves, borders
       or radiographic signs, so do not require such signs and do not assume they were seen.
       - >= 0.70: strong evidence.  0.40-0.70: moderate.  < 0.40: weak.
       - A 'Model referral flag' on a finding means that finding is low-confidence.
       - The ECG and chest X-ray models are multi-label: every condition gets its own independent probability
         (they can all be high together). A higher probability for one condition is therefore NOT evidence against
         another, and a challenge that one strong finding mimics, masks or explains another cannot be rejected by
         comparing their probabilities. Only the skin model's classes compete (they sum to 100%).
    2. Assess each modality independently, then integrate:
       - final_verdict is the most clinically urgent finding with strong evidence, using the model's own label
         (never more specific than the model, e.g. not 'acute' when the model says acute or old).
       - Put every other clinically relevant finding from every modality (including benign or lower-urgency ones,
         such as a benign skin lesion or an X-ray finding) in secondary_findings with its probability and follow-up.
       - Findings in unrelated organ systems (e.g. a skin lesion vs a cardiac finding) must not raise or lower
         confidence in each other. Related findings (e.g. cardiac ECG and cardiac X-ray signs) may support each other.
    3. This system receives images only; missing symptoms, biomarkers or history is expected. Do not downgrade a
       strong finding to Inconclusive for that reason alone; instead list the confirmatory tests (e.g. troponin,
       serial ECG, echocardiography, biopsy) in the audit_trail as next steps. Next steps and secondary_findings
       follow-ups must be diagnostic only (tests, imaging, specialist review), never treatment.
    4. Set final_verdict to '{REFERRAL}' only when: the lead finding is below 0.70 or has a
       Model referral flag, or two strong findings give conflicting answers about the same organ system.
       Still fill secondary_findings in that case.
    {_ruling_rules(current_round, max_rounds, questions, list(raised))}
    6. confidence_score must not exceed the model's calibrated probability for the final_verdict diagnosis.
    7. Give no weight to arguments that rely on image features not listed in the patient summary, or to quotes and
       citations that the '[System check: ...]' line marks as not found in the retrieved passages or off-topic.
       Count a guideline quote as support for a claim only if the check says it bears directly on the claim; a
       quote marked 'topic only' is background and does not make the claim 'Supported'.
       Provide an articulate audit_trail: clinical rationale, which arguments prevailed, and recommended next steps.

    {GROUNDING_RULE}
    """

    human_prompt = f"""
    Patient Clinical Summary:
    {patient_summary}

    Debate History:
    {chr(10).join(state['debate_history'])}
    """

    verdict, model, tokens = _invoke_verdict(
        [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)], input_data, current_round)
    calls = list(state.get("llm_calls") or []) + [call_record("moderator", current_round, model, tokens)]

    _enforce_model_limits(verdict, input_data)

    if questions:
        challenges, ignored = _later_round_rulings(verdict, state.get("challenges"), current_round)
    else:
        challenges, _ = _first_round_rulings(verdict, raised, input_data)
        ignored = 0
    ignored_total = (state.get("ignored_challenges") or 0) + ignored

    # The action is decided in code from the rulings: another round only for carried open questions
    more = bool(carried_questions(challenges)) and current_round < max_rounds
    verdict.action = "continue_debate" if more else "finalize"

    update = {"verdict": verdict, "current_round": current_round + 1, "challenges": challenges,
              "ignored_challenges": ignored, "llm_calls": [calls[-1]]}
    if current_round == 1:
        update["round1_verdict"] = verdict.final_verdict

    if more:
        update["debate_history"] = [_round_note(challenges, verdict, current_round)]
    else:
        _apply_end_rule(verdict, challenges, current_round)
        _ensure_coverage(verdict, input_data)
    state_for_metrics = dict(state, round1_verdict=update.get("round1_verdict", state.get("round1_verdict")))
    verdict.debate_metrics = _metrics(state_for_metrics, challenges, verdict, current_round, calls, ignored_total)
    verdict.challenge_log = challenges
    verdict.quote_checks = [{"round": c.get("round"), "quote": d["quote"], "claim": d["claim"], "label": d["label"]}
                            for c in state.get("evidence_checks") or [] for d in c.get("quote_relevance") or []]
    return update
