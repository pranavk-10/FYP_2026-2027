"""
Skeptic: argues the challenges the system selected from the model outputs (challenges.py), and may add one of its
own. The system, not the LLM, decides what is challenged and how likely each alternative is, so the important
question is always asked and weak alternatives are not inflated. Round 2+: replies 'Resolved' / 'Still open' to the
questions the Moderator left open, with no new challenges.
"""
import re

from langchain_core.messages import SystemMessage, HumanMessage
from llm import invoke, backup_note, call_record
from state import (DiagnosticState, clean_response, format_patient_summary, GROUNDING_RULE, carried_questions,
                   format_questions)
from challenges import build_candidates, own_challenge_likelihood
from dotenv import load_dotenv

load_dotenv()

MAX_OWN = 1                 # own challenges the Skeptic may add to the system's list
MAX_OWN_IF_NONE = 2         # ... when the system found nothing to challenge

TYPE_NAMES = {"referral": "Referral flag", "mimic": "Mimic (same model)", "ranking": "Ranking (other organ)",
              "watch-list": "Watch-list", "grounding": "Grounding", "own": "Skeptic's own"}


def _round1_prompt(candidates, n_own):
    if candidates:
        listed = "\n".join(f"{c['id']} [{TYPE_NAMES[c['type']]}]: {c['challenge']} (based on {c['based_on']}; "
                           f"likelihood vs lead: {c['likelihood']})" for c in candidates)
        task = (
            "The system has already selected the challenges below from the model outputs and computed each "
            "alternative's likelihood from the calibrated probabilities. You do not choose or rate them: argue each "
            "one as strongly as the data honestly allows.\n\n"
            f"CHALLENGES:\n{listed}\n\n"
            "For EVERY ID write one line '<ID>: <argument>' (under 40 words): the strongest case for the challenge "
            "from the reported probabilities, tiers, referral flags and blood counts, and the diagnostic test that "
            "would settle it. If the data clearly answers a challenge, say so honestly (start with 'Weak:'); never "
            "invent support.\n"
            f"Then you may add ONE challenge of your own that the list misses, as 'C{len(candidates) + 1} (own): "
            "<alternative> | based on: <finding exactly as written in the summary> | <argument under 40 words>'. "
            "It must rest on a reported finding (detected or watch-list result, referral flag or out-of-range blood "
            "count) and must not repeat a listed challenge. Otherwise write 'No own challenge'.\n")
    else:
        task = (
            "The system found nothing in the model outputs to challenge (no competing strong finding, referral "
            f"flag or watch-list result). You may raise up to {n_own} challenges of your own, each as "
            "'C<n> (own): <alternative> | based on: <finding exactly as written in the summary> | <argument under 40 "
            "words>', numbered from C1. Each must rest on a reported finding (detected or watch-list result, "
            "referral flag or out-of-range blood count). If nothing does, write 'No own challenge'.\n")
    return (
        "You are the Skeptic / Challenger in a Multidisciplinary Medical Team. Your role is to stop the team "
        "anchoring on the Advocate's lead diagnosis.\n" + task +
        "Finish with one line 'Conclusion: ' and 1-2 sentences to the Advocate. Do not write likelihood words "
        "(Higher, Similar, Lower), ratios or new numbers: the system adds them. No table. Under 220 words.\n"
        + GROUNDING_RULE
    )


def _later_round_prompt(current_round):
    return (
        f"You are the Skeptic in a Multidisciplinary Medical Team. This is round {current_round}. The Moderator left "
        "only the open questions below unresolved, and the Advocate has answered them. You may discuss ONLY these "
        "questions: do NOT raise new challenges, alternatives or findings (they will be ignored). For each question "
        "give a Markdown table row (ID | Does the Advocate's answer resolve it? | Reason), writing 'Resolved' or "
        "'Still open', with a reason based on the reported probabilities, referral flags or the evidence check. "
        "Concede a question when the data answers it; keep it open only when the data cannot decide it. "
        "Under 150 words.\n"
        + GROUNDING_RULE
    )


_ID_LINE = re.compile(r"^[\s|*\-#>]*\**\s*(C\d+)\s*\**\s*(\(own\))?\s*\**\s*[:|.)\-–]\s*(.*)$", re.I)


def parse_reply(text):
    """{ID: argument}, [own challenge lines] and the conclusion from the Skeptic's reply."""
    args, own, conclusion, current = {}, [], "", None
    for line in (text or "").splitlines():
        stripped = line.strip().strip("*").strip()
        m = _ID_LINE.match(line)
        if m:
            cid, is_own, body = m.group(1).upper(), bool(m.group(2)), m.group(3).strip(" |*")
            current = ("own", len(own)) if is_own or "based on:" in body.lower() else ("arg", cid)
            if current[0] == "own":
                own.append((cid, body))
            elif cid not in args:
                args[cid] = body
            else:
                current = None
            continue
        if re.match(r"conclusion\s*:", stripped, re.I):
            conclusion = re.sub(r"^conclusion\s*:\s*", "", stripped, flags=re.I)
            current = ("conclusion", None)
        elif stripped and current:
            # a wrapped line continues the previous item
            kind, key = current
            if kind == "arg":
                args[key] += " " + stripped
            elif kind == "own":
                own[key] = (own[key][0], own[key][1] + " " + stripped)
            else:
                conclusion += " " + stripped
    return args, own, conclusion.strip()


def _own_challenges(own_lines, candidates, input_data, lead, limit):
    """Validated own challenges, renumbered after the system's candidates."""
    out = []
    listed = {(c.get("alternative") or "").lower() for c in candidates}
    for _, body in own_lines:
        parts = [p.strip() for p in body.split("|")]
        if len(parts) < 2:
            continue
        alternative = parts[0]
        based_on = next((re.sub(r"^based on\s*:\s*", "", p, flags=re.I) for p in parts[1:]
                         if p.lower().startswith("based on")), parts[1])
        argument = " ".join(p for p in parts[1:] if not p.lower().startswith("based on")).strip() or alternative
        argument = re.sub(r"^(?:argument|reason)\s*:\s*", "", argument, flags=re.I)
        finding, lik = own_challenge_likelihood(based_on, input_data, lead)
        if finding and finding["label"].lower() in listed:
            continue                                     # repeats a listed challenge
        out.append({"type": "own", "about_lead": False, "challenge": f"{alternative}: {argument}"[:300],
                    "based_on": based_on[:120], "alternative": alternative[:80],
                    "alt_p": finding["p"] if finding else None,
                    "likelihood": lik or ("n/a (blood count)" if _LAB.search(based_on) else
                                          "n/a (not a reported model finding)"), "modality": None,
                    "source": "skeptic", "argument": argument[:300]})
        if len(out) >= limit:
            break
    for i, c in enumerate(out, len(candidates) + 1):
        c["id"] = f"C{i}"
    return out


_LAB = re.compile(r"\blabs?\b|cbc|blood count|ha?emoglobin|\bhb\b|wbc|platelet|neutroph|lymphoc|eosinoph|"
                  r"\brbc\b|ha?ematocrit|\bmcv\b|\bmch\b", re.I)


def _cell(text):
    return re.sub(r"\s+", " ", str(text or "")).replace("|", "/").strip()


def render(candidates, own, args, conclusion):
    """The Skeptic's turn as the debate sees it: one table row per challenge, with the system's fields."""
    rows = candidates + own
    if not rows:
        return ("No challenge: the system found no competing finding, referral flag or watch-list result, and the "
                "Skeptic raised none.\n\nConclusion: " + (conclusion or "The lead diagnosis stands unchallenged."))
    n_sys = len(candidates)
    head = (f"Challenges C1-C{n_sys} were selected by the system from the model outputs; " if n_sys else "") + \
        "'Likelihood vs lead' is computed from the calibrated probabilities, not by the Skeptic."
    lines = [head, "", "| ID | Type | Challenge | Based on | Likelihood vs lead | Skeptic's argument |",
             "|---|---|---|---|---|---|"]
    for c in rows:
        arg = c.get("argument") if c["type"] == "own" else args.get(c["id"], "(not argued by the Skeptic)")
        challenge = c["alternative"] if c["type"] == "own" else c["challenge"]
        lines.append(f"| {c['id']} | {TYPE_NAMES[c['type']]} | {_cell(challenge)} | {_cell(c['based_on'])} | "
                     f"{_cell(c['likelihood'])} | {_cell(arg)} |")
    if conclusion:
        lines += ["", f"Conclusion: {conclusion}"]
    return "\n".join(lines)


def skeptic_node(state: DiagnosticState):
    current_round = state.get("current_round", 1)
    print("\n--- Skeptic ---")
    debate_history = state.get("debate_history", [])
    advocate_argument = debate_history[-1] if debate_history else ""
    input_data = state.get("input_data", {})
    patient_summary = format_patient_summary(input_data)

    questions = carried_questions(state.get("challenges")) if current_round > 1 else []
    if questions:
        system_prompt = _later_round_prompt(current_round)
        human_prompt = (f"Patient Clinical Summary:\n{patient_summary}\n\nOpen questions:\n"
                        f"{format_questions(questions)}\n\nAdvocate's answers:\n{advocate_argument}")
        # gpt-oss spends hidden reasoning tokens from max_tokens; 1536 keeps the reply from being cut off
        response, model, tokens = invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
                                         temperature=0.3, max_tokens=1536)
        clean_text = clean_response(response.content) + backup_note(model)
        print(clean_text)
        return {"debate_history": [f"Skeptic: {clean_text}"],
                "llm_calls": [call_record("skeptic", current_round, model, tokens)]}

    lead, candidates = build_candidates(input_data, advocate_argument, patient_summary)
    n_own = MAX_OWN if candidates else MAX_OWN_IF_NONE
    human_prompt = f"Patient Clinical Summary:\n{patient_summary}\n\nAdvocate Argument:\n{advocate_argument}"
    response, model, tokens = invoke([SystemMessage(content=_round1_prompt(candidates, n_own)),
                                      HumanMessage(content=human_prompt)], temperature=0.3, max_tokens=1536)
    reply = clean_response(response.content)
    args, own_lines, conclusion = parse_reply(reply)
    own = _own_challenges(own_lines, candidates, input_data, lead, n_own)
    for c in candidates:
        c["argument"] = args.get(c["id"], "")
    clean_text = render(candidates, own, args, conclusion) + backup_note(model)

    print(clean_text)
    return {"debate_history": [f"Skeptic: {clean_text}"],
            "skeptic_challenges": candidates + own,
            "lead_finding": {k: lead[k] for k in ("label", "p", "modality")} if lead else None,
            "llm_calls": [call_record("skeptic", current_round, model, tokens)]}
