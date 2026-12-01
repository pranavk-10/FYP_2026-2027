import json
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from state import DiagnosticState, clean_response, format_patient_summary, GROUNDING_RULE
from dotenv import load_dotenv

load_dotenv()

def advocate_node(state: DiagnosticState):
    current_round = state.get("current_round", 1)
    print(f"\n--- Round {current_round} : Advocate ---")
    
    # low reasoning effort: hidden reasoning tokens count against max_tokens and the 8k tokens/min limit
    llm = ChatGroq(model_name="openai/gpt-oss-120b", temperature=0.2, max_tokens=1536, max_retries=3,
                   reasoning_effort="low")
    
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
            + GROUNDING_RULE
        )
        human_prompt = f"Patient Clinical Summary:\n{patient_summary}"
    else:
        # Multi-turn Round: directly counter the Skeptic and integrate RAG evidence
        prior_context = "\n".join(debate_history[-3:])
        system_prompt = (
            "You are the Lead Diagnostician (Advocate). "
            "Review the Skeptic's challenges, the Evidence-Checker's findings and the Moderator's notes from the previous round. "
            "Directly address the Skeptic's counter-arguments and any open question the Moderator raised: defend why your "
            "primary diagnosis remains most compelling, or explain why the Skeptic's alternatives are less likely based on the available data. "
            "Do not merely repeat your previous statement; advance the clinical argument concisely (under 250 words).\n"
            + GROUNDING_RULE
        )
        human_prompt = (
            f"Patient Clinical Summary:\n{patient_summary}\n\n"
            f"Recent Debate History:\n{prior_context}"
        )
    
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
    clean_text = clean_response(response.content)
    
    print(clean_text)
    return {"debate_history": [f"Advocate: {clean_text}"]}