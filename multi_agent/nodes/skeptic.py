from langchain_core.messages import SystemMessage, HumanMessage
from llm import invoke, backup_note, call_record
from state import (DiagnosticState, clean_response, format_patient_summary, GROUNDING_RULE, carried_questions,
                   format_questions)
from dotenv import load_dotenv

load_dotenv()

MAX_CHALLENGES = 4

ROUND1_PROMPT = (
    "You are the Skeptic / Challenger in a Multidisciplinary Medical Team. "
    "Your role is to rigorously challenge the Advocate's primary diagnosis and prevent diagnostic anchoring. "
    "1. Examine the Top Differential probabilities, watchlist conditions, referral flags and negative findings that could point to an alternative diagnosis. "
    "2. Formulate the TOP 2-3 most plausible alternative differential diagnoses in a concise Markdown table "
    "   (ID | Condition | Plausibility / Mechanism | Key Clues from Data | Likelihood vs Primary). "
    "   Number the rows C1, C2, C3 in the ID column; the Moderator rules on each ID. "
    "   Base each alternative on a finding the models reported (detected, watch-list or referral flag). Do not "
    "   build mechanisms that link unrelated low-probability findings. In 'Likelihood vs Primary' write only "
    "   Higher, Similar or Lower with a few words of reason; never compute ratios or new numbers. "
    "3. Provide a brief 1-2 sentence concluding challenge to the Advocate. "
    "Also challenge any claim by the Advocate that describes image features the summary does not list, or that "
    f"recommends treatment: give such a challenge the next ID as a bullet after the table (at most {MAX_CHALLENGES} "
    "IDs in total). Keep the whole answer under 200 words, with table cells under 20 words.\n"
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


def skeptic_node(state: DiagnosticState):
    current_round = state.get("current_round", 1)
    print("\n--- Skeptic ---")
    debate_history = state.get("debate_history", [])
    advocate_argument = debate_history[-1] if debate_history else ""
    patient_summary = format_patient_summary(state.get("input_data", {}))

    questions = carried_questions(state.get("challenges")) if current_round > 1 else []
    if questions:
        system_prompt = _later_round_prompt(current_round)
        human_prompt = (f"Patient Clinical Summary:\n{patient_summary}\n\nOpen questions:\n"
                        f"{format_questions(questions)}\n\nAdvocate's answers:\n{advocate_argument}")
    else:
        system_prompt = ROUND1_PROMPT
        human_prompt = f"Patient Clinical Summary:\n{patient_summary}\n\nAdvocate Argument:\n{advocate_argument}"

    # gpt-oss spends hidden reasoning tokens from max_tokens; low effort keeps the table from being cut off
    response, model, tokens = invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
                                     temperature=0.3, max_tokens=1536)
    clean_text = clean_response(response.content) + backup_note(model)

    print(clean_text)
    return {"debate_history": [f"Skeptic: {clean_text}"],
            "llm_calls": [call_record("skeptic", current_round, model, tokens)]}
