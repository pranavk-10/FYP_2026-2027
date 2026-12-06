from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from llm import invoke, backup_note, call_record
from state import (DiagnosticState, clean_response, format_patient_summary, GROUNDING_RULE, carried_questions,
                   format_questions)

load_dotenv()

def advocate_node(state: DiagnosticState):
    current_round = state.get("current_round", 1)
    print(f"\n--- Round {current_round} : Advocate ---")

    debate_history = state.get("debate_history", [])
    patient_summary = format_patient_summary(state.get("input_data", {}))

    if current_round == 1 or not debate_history:
        # Initial Round: formulate primary diagnostic hypothesis
        system_prompt = (
            "You are the Lead Diagnostician (Advocate) in a Multidisciplinary Medical Team. "
            "Analyze the patient data and formulate the most compelling primary diagnosis based on objective findings.\n"
            "Clinical Evaluation Principles:\n"
            "1. Assess each available modality (Cardiac ECG, Pulmonary X-Ray, Dermoscopy Skin lesion, Blood Labs) on its own first, "
            "then integrate them. Lead with the most clinically urgent finding, but state every other clinically relevant finding "
            "and whether it is related to or independent of the lead finding. A lower probability in one modality is not a reason to drop it.\n"
            "2. If an imaging modality presents a predominantly normal/benign baseline but contains secondary watchlist flags, "
            "acknowledge the study as predominantly normal while evaluating secondary signals for clinical correlation.\n"
            "3. For dermatological findings, triage benign vs. malignant concern from the predicted classes and their probabilities.\n"
            "4. Be clinically rigorous, concise (under 250 words), and justify your position with specific evidence from the data.\n"
            "5. Use one bullet per finding, with that finding's own probability and tier. For labs, state how many values "
            "are out of range and name them; do not call the panel normal if any value is flagged.\n"
            "6. End with diagnostic next steps only (tests, imaging, specialist review), never treatment.\n"
            "7. Make the very last line 'Lead diagnosis: <the finding's label exactly as written in the summary>' "
            "(the system reads it to set up the Skeptic's challenges).\n"
            + GROUNDING_RULE
        )
        human_prompt = f"Patient Clinical Summary:\n{patient_summary}"
    else:
        # Later round: answer only the questions the Moderator left open (no new arguments, no restating the case)
        questions = carried_questions(state.get("challenges"))
        prior_context = "\n".join(debate_history[-2:])   # previous Evidence-Checker and Moderator turns
        system_prompt = (
            f"You are the Lead Diagnostician (Advocate). This is round {current_round}. The Moderator left the open "
            "questions below unresolved. Answer ONLY these questions, one short paragraph each, starting with its ID "
            "(e.g. 'C2:'). For each, say whether the reported probabilities, referral flags and the evidence check "
            "settle it, and how. If the data cannot settle it, say so plainly and name the diagnostic test that "
            "would. Do not restate your full case and do not raise new findings. Under 200 words.\n"
            + GROUNDING_RULE
        )
        human_prompt = (
            f"Patient Clinical Summary:\n{patient_summary}\n\n"
            f"Open questions:\n{format_questions(questions)}\n\n"
            f"Previous round (evidence check and Moderator):\n{prior_context}"
        )

    response, model, tokens = invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
                                     temperature=0.2, max_tokens=1536)
    clean_text = clean_response(response.content) + backup_note(model)

    print(clean_text)
    return {"debate_history": [f"Advocate: {clean_text}"],
            "llm_calls": [call_record("advocate", current_round, model, tokens)]}
