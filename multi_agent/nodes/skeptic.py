import json
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from state import DiagnosticState, clean_response, format_patient_summary, GROUNDING_RULE
from dotenv import load_dotenv

load_dotenv()

def skeptic_node(state: DiagnosticState):
    print("\n--- Skeptic ---")
    # gpt-oss spends hidden reasoning tokens from max_tokens; low effort keeps the table from being cut off
    llm = ChatGroq(model_name="openai/gpt-oss-120b", temperature=0.3, max_tokens=1536, max_retries=3,
                   reasoning_effort="low")
    
    debate_history = state.get("debate_history", [])
    advocate_argument = debate_history[-1] if debate_history else ""
    patient_summary = format_patient_summary(state.get("input_data", {}))
    
    system_prompt = (
        "You are the Skeptic / Challenger in a Multidisciplinary Medical Team. "
        "Your role is to rigorously challenge the Advocate's primary diagnosis and prevent diagnostic anchoring. "
        "1. Examine the Top Differential probabilities, watchlist conditions, referral flags and negative findings that could point to an alternative diagnosis. "
        "2. Formulate the TOP 2-3 most plausible alternative differential diagnoses in a concise Markdown table "
        "   (Condition | Plausibility / Mechanism | Key Clues from Data | Likelihood vs Primary). "
        "   Base each alternative on a finding the models reported (detected, watch-list or referral flag). Do not "
        "   build mechanisms that link unrelated low-probability findings. In 'Likelihood vs Primary' write only "
        "   Higher, Similar or Lower with a few words of reason; never compute ratios or new numbers. "
        "3. Provide a brief 1-2 sentence concluding challenge to the Advocate. "
        "Also challenge any claim by the Advocate that describes image features the summary does not list, or that "
        "recommends treatment. Keep the whole answer under 200 words, with table cells under 20 words.\n"
        + GROUNDING_RULE
    )
    human_prompt = f"Patient Clinical Summary:\n{patient_summary}\n\nAdvocate Argument:\n{advocate_argument}"
    
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
    clean_text = clean_response(response.content)
    
    print(clean_text)
    return {"debate_history": [f"Skeptic: {clean_text}"]}