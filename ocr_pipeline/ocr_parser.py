import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


CBC_PARAMS = ["hemoglobin", "rbc", "wbc", "platelets", "hematocrit", "mcv", "mch", "mchc",
              "neutrophils", "lymphocytes", "monocytes", "eosinophils", "basophils"]

_NUM = {"type": ["number", "null"]}
_STR = {"type": ["string", "null"]}

# One CBC parameter: value, unit, and the reference range printed on the report (same unit as value)
_PARAM = {
    "type": ["object", "null"],
    "properties": {"value": _NUM, "unit": _STR, "reference_low": _NUM, "reference_high": _NUM},
    "required": ["value", "unit", "reference_low", "reference_high"],
    "additionalProperties": False,
}

CBC_SCHEMA = {
    "type": "object",
    "properties": {
        "patient": {
            "type": "object",
            "properties": {"name": _STR, "age": _NUM, "gender": _STR},
            "required": ["name", "age", "gender"],
            "additionalProperties": False,
        },
        "cbc": {
            "type": "object",
            "properties": {k: _PARAM for k in CBC_PARAMS},
            "required": CBC_PARAMS,
            "additionalProperties": False,
        },
    },
    "required": ["patient", "cbc"],
    "additionalProperties": False,
}


def extract_cbc_json(extracted_text):

    prompt = f"""
You are a medical laboratory report extraction system.

Extract the CBC values from the OCR text.

IMPORTANT:

1. Extract ONLY values explicitly present in the OCR text.
2. NEVER invent a missing value.
3. NEVER calculate a medical value.
4. If a parameter is present in the OCR text, it MUST be extracted.
5. Pay special attention to:
   - TOTAL RBC COUNT
   - PLATELET COUNT
   - HEMOGLOBIN
   - TOTAL LEUKOCYTE COUNT
6. The report may use different units. Normalize them according to
   the requested output schema.
7. Do not provide a diagnosis.
8. Return ONLY JSON.

UNIT NORMALIZATION:

Hemoglobin:
- Always return g/dL.

RBC:
- If the report says million/cumm, million/mm3, or million/µL,
  return million/µL.
- Example:
  5 million/cumm -> 5 million/µL

WBC:
- Always return /µL.
- Example:
  5,100 cumm -> 5100 /µL

Platelets:
- Always return /µL.
- Example:
  3.5 lakhs/cumm -> 350000 /µL
  3.5 lakh/cumm -> 350000 /µL
  350 x 10^3/µL -> 350000 /µL

Hematocrit:
- Always return %.

MCV:
- Always return fL.

MCH:
- Always return pg.

MCHC:
- Always return %.

Differential counts:
- Neutrophils, lymphocytes, monocytes, eosinophils and basophils
  should always be returned as %.

IMPORTANT:
The words "lakhs", "lakh", "million", "cumm", etc. may appear
in the OCR text. Normalize the numerical value and unit correctly.

REFERENCE RANGES:
- If the report prints a reference range for a parameter, return it as
  reference_low and reference_high, converted to the SAME unit as the value.
  Example: platelets 3.5 lakhs/cumm with range 1.5 - 4.1 ->
  value 350000, reference_low 150000, reference_high 410000.
- "< 2" means reference_low 0, reference_high 2.
- If no range is printed, return null for both. Never invent a range.

OCR TEXT:
-------------------------
{extracted_text}
-------------------------
"""

    messages = [
        {"role": "system", "content": "You extract structured laboratory data. You must follow the JSON schema exactly."},
        {"role": "user", "content": prompt},
    ]

    # gpt-oss spends hidden reasoning tokens from the same budget, and the 13-parameter JSON with
    # reference ranges is long; the default limit sometimes cut it off (Groq 400 json_validate_failed).
    # Low reasoning effort + a larger budget, and one retry if the output is still invalid.
    last_error = None
    for _ in range(2):
        try:
            response = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "cbc_report", "strict": True, "schema": CBC_SCHEMA},
                },
                temperature=0,
                reasoning_effort="low",
                max_completion_tokens=4096,
            )
            break
        except Exception as e:
            last_error = e
            print(f"[OCR] CBC extraction returned invalid JSON, retrying once: {str(e)[:150]}")
    else:
        raise last_error

    result = response.choices[0].message.content

    return json.loads(result)