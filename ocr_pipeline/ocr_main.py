import os
import io
import json
import tempfile
from typing import Optional, Dict, Any
import pytesseract
from PIL import Image

# Automatically configure Tesseract binary path on Windows if present
if os.name == 'nt':
    standard_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(standard_tesseract):
        pytesseract.pytesseract.tesseract_cmd = standard_tesseract

# Support relative or absolute import of ocr_parser
try:
    from .ocr_parser import extract_cbc_json
except ImportError:
    try:
        from ocr_pipeline.ocr_parser import extract_cbc_json
    except ImportError:
        from ocr_parser import extract_cbc_json


MIN_OCR_WIDTH = 2400   # px; smaller images are upscaled so decimal points survive OCR ("31.5" was read as "315")
TESSERACT_CONFIG = "--psm 6"   # read the page as one block, line by line: keeps each table row together
# (the default layout mode read a scanned table column by column, so values drifted onto the wrong tests)


def ocr_image(img: Image.Image) -> str:
    """Tesseract on a lab report image: greyscale, upscale small images, light contrast stretch, row mode."""
    from PIL import ImageOps
    img = ImageOps.exif_transpose(img).convert("L")
    if img.width < MIN_OCR_WIDTH:
        scale = MIN_OCR_WIDTH / img.width
        img = img.resize((MIN_OCR_WIDTH, int(img.height * scale)), Image.LANCZOS)
    img = ImageOps.autocontrast(img, cutoff=1)
    return pytesseract.image_to_string(img, config=TESSERACT_CONFIG).strip()


def extract_text(file_path: str) -> str:
    """Extracts raw text from an image or PDF file on disk."""
    try:
        if not os.path.exists(file_path):
            return f"File not found: {file_path}"

        extension = os.path.splitext(file_path)[1].lower()

        # IMAGE
        if extension in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"]:
            return ocr_image(Image.open(file_path))

        # PDF
        elif extension == ".pdf":
            with open(file_path, "rb") as f:
                return pdf_text(f.read())

        else:
            return f"Unsupported file type: {extension}"

    except Exception as e:
        return f"An error occurred: {e}"


def extract_text_from_bytes(file_bytes: bytes, filename: str = "report.jpg") -> str:
    """Extracts raw text directly from in-memory file bytes (image or PDF)."""
    extension = os.path.splitext(filename)[1].lower()
    if not extension:
        extension = ".jpg"

    # Images: Process directly in-memory with PIL & pytesseract
    if extension in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"]:
        print(f"[OCR] Image format detected ({extension}). Running Tesseract OCR...")
        text = ocr_image(Image.open(io.BytesIO(file_bytes)))
        print(f"[OCR] Tesseract extracted {len(text)} characters.")
        return text

    elif extension == ".pdf":
        print("[OCR] PDF document detected.")
        try:
            return pdf_text(file_bytes)
        except Exception as err:
            raise RuntimeError(f"Failed to extract text from PDF: {str(err)}")

    else:
        raise ValueError(f"Unsupported file format: {extension}")


def pdf_text(file_bytes: bytes) -> str:
    """Text of every PDF page: the embedded text layer when the page has one (digital reports), otherwise
    OCR of the page rendered at 300 DPI (scanned reports). Uses PyMuPDF, so no Poppler install is needed
    (the old pdf2image path needed Poppler and fell back to text-layer only, which returns nothing for scans)."""
    import pymupdf
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    pages = []
    for number, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if len(text) < 50:   # no usable text layer: scanned page
            pix = page.get_pixmap(dpi=300)
            text = ocr_image(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
            method = "OCR (scanned page)"
        else:
            method = "text layer"
        print(f"[OCR]   -> Page {number}/{doc.page_count}: {len(text)} characters ({method})")
        pages.append(f"--- Page {number} ---\n{text}")
    return "\n\n".join(pages)


# Standard adult reference ranges, used when the report does not print its own range.
# Sex-specific where they differ; "any" is used when sex is unknown.
DEFAULT_RANGES = {
    "hemoglobin":  {"M": (13.0, 17.0), "F": (12.0, 15.0), "any": (12.0, 17.0)},
    "rbc":         {"M": (4.5, 5.5), "F": (3.8, 4.8), "any": (3.8, 5.5)},
    "hematocrit":  {"M": (40.0, 50.0), "F": (36.0, 46.0), "any": (36.0, 50.0)},
    "wbc":         {"any": (4000.0, 11000.0)},
    "platelets":   {"any": (150000.0, 450000.0)},
    "mcv":         {"any": (83.0, 101.0)},
    "mch":         {"any": (27.0, 32.0)},
    "mchc":        {"any": (31.5, 34.5)},
    "neutrophils": {"any": (40.0, 80.0)},
    "lymphocytes": {"any": (20.0, 40.0)},
    "monocytes":   {"any": (2.0, 10.0)},
    "eosinophils": {"any": (1.0, 6.0)},
    "basophils":   {"any": (0.0, 2.0)},
}
DEFAULT_UNITS = {"hemoglobin": "g/dL", "rbc": "million/µL", "hematocrit": "%", "wbc": "/µL", "platelets": "/µL",
                 "mcv": "fL", "mch": "pg", "mchc": "%"}

LAB_NAMES = {"hemoglobin": "Hemoglobin", "rbc": "RBC count", "hematocrit": "Hematocrit", "wbc": "WBC count",
             "platelets": "Platelets", "mcv": "MCV", "mch": "MCH", "mchc": "MCHC", "neutrophils": "Neutrophils",
             "lymphocytes": "Lymphocytes", "monocytes": "Monocytes", "eosinophils": "Eosinophils",
             "basophils": "Basophils"}

# Short textbook meaning of each out-of-range result (possible causes, not a diagnosis)
MEANING = {
    ("hemoglobin", "low"): "anemia", ("hemoglobin", "high"): "polycythemia or dehydration",
    ("rbc", "low"): "anemia", ("rbc", "high"): "polycythemia or dehydration",
    ("hematocrit", "low"): "anemia", ("hematocrit", "high"): "polycythemia or dehydration",
    ("wbc", "low"): "leukopenia", ("wbc", "high"): "leukocytosis (infection, inflammation or stress)",
    ("platelets", "low"): "thrombocytopenia (bleeding risk)", ("platelets", "high"): "thrombocytosis",
    ("mcv", "low"): "microcytosis (e.g. iron deficiency, thalassemia trait)",
    ("mcv", "high"): "macrocytosis (e.g. B12/folate deficiency, liver disease)",
    ("mch", "low"): "hypochromia", ("mch", "high"): "macrocytosis",
    ("mchc", "low"): "hypochromia", ("mchc", "high"): "possible spherocytosis or sample artefact",
    ("neutrophils", "low"): "neutropenia", ("neutrophils", "high"): "neutrophilia (bacterial infection, stress, steroids)",
    ("lymphocytes", "low"): "lymphopenia (acute stress, steroids, some infections)",
    ("lymphocytes", "high"): "lymphocytosis (often viral infection)",
    ("monocytes", "low"): "monocytopenia (rarely significant alone)",
    ("monocytes", "high"): "monocytosis (chronic infection or inflammation)",
    ("eosinophils", "low"): "eosinopenia (rarely significant alone)",
    ("eosinophils", "high"): "eosinophilia (allergy, parasitic infection)",
    ("basophils", "low"): "low basophils (not significant)", ("basophils", "high"): "basophilia (allergy, rarely marrow disorders)",
}


def _sex_key(gender):
    g = str(gender or "").strip().lower()
    return "M" if g in ("m", "male") else "F" if g in ("f", "female") else "any"


# Values outside these bounds (in the normalised units) are not physiologically possible for an adult CBC and
# almost always come from an OCR or unit error (e.g. a lost decimal point: haematocrit "315 %"). They are marked
# 'unverified' instead of being flagged, so the agents are told to check the report rather than given a false
# abnormality.
PLAUSIBLE = {"hemoglobin": (2, 25), "rbc": (0.8, 9), "hematocrit": (8, 75), "wbc": (300, 300000),
             "platelets": (2000, 2000000), "mcv": (45, 150), "mch": (10, 50), "mchc": (20, 45),
             "neutrophils": (0, 100), "lymphocytes": (0, 100), "monocytes": (0, 100), "eosinophils": (0, 100),
             "basophils": (0, 100)}


def _plausible_range(key, value, low, high):
    """True if a printed range looks usable: positive, ordered, near the value's scale, and within a factor
    of 3 of the standard adult range (a misread range such as platelets '15-41 lakhs' instead of '1.5-4.1'
    becomes 1,500,000-4,100,000 and is rejected)."""
    if low is None or high is None or low < 0 or high <= low:
        return False
    if not (high * 50 >= value and (low == 0 or low <= value * 50)):
        return False
    d_low, d_high = DEFAULT_RANGES[key]["any"]
    mid, d_mid = (low + high) / 2, (d_low + d_high) / 2
    return d_mid / 3 <= mid <= d_mid * 3


def _flag_parameter(key, item, sex):
    value = item.get("value")
    if value is None:
        return None
    unit = item.get("unit") or DEFAULT_UNITS.get(key, "%")
    lo_ok, hi_ok = PLAUSIBLE[key]
    if not lo_ok <= value <= hi_ok:
        return {"value": value, "unit": unit, "flag": "unverified", "reference_low": None, "reference_high": None,
                "range_source": "value outside the possible range: probable reading error"}
    low, high = item.get("reference_low"), item.get("reference_high")
    if _plausible_range(key, value, low, high):
        source = "report"
    else:
        ranges = DEFAULT_RANGES[key]
        low, high = ranges.get(sex, ranges["any"])
        source = "standard adult range"
    flag = "low" if value < low else "high" if value > high else "normal"
    return {"value": value, "unit": unit, "flag": flag,
            "reference_low": low, "reference_high": high, "range_source": source}


def _enrich_clinical_flags(raw_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flags every extracted CBC value as low / normal / high. The reference range printed on the report is
    used when present; otherwise a standard adult range (sex-specific for Hb, RBC and HCT).
    The output keeps the hemoglobin / wbc_count / platelets keys used by the debate and the frontend.
    """
    cbc = raw_json.get("cbc", {}) or {}
    patient = raw_json.get("patient", {}) or {}
    sex = _sex_key(patient.get("gender"))
    age = patient.get("age")

    flags, abnormalities, unverified = {}, [], []
    for key in DEFAULT_RANGES:
        result = _flag_parameter(key, cbc.get(key) or {}, sex)
        if result is None:
            continue
        flags[key] = result
        if result["flag"] == "unverified":
            unverified.append(f"{LAB_NAMES[key]} read as {result['value']:g} {result['unit']}, which is not possible; "
                              "probable reading error, check the original report")
        elif result["flag"] != "normal":
            fmt = lambda x: f"{x:g}"
            abnormalities.append(
                f"{'Low' if result['flag'] == 'low' else 'High'} {LAB_NAMES[key]} "
                f"({fmt(result['value'])} {result['unit']}; ref {fmt(result['reference_low'])}-"
                f"{fmt(result['reference_high'])}) - {MEANING[(key, result['flag'])]}")

    def headline(key):
        f = flags.get(key)
        return {"value": f["value"], "unit": f["unit"], "flag": f["flag"]} if f else None

    note = None
    if isinstance(age, (int, float)) and age < 18 and any(f["range_source"] != "report" for f in flags.values()):
        note = "Patient is under 18; standard adult ranges were used where the report gave none."

    return {
        "patient": patient,
        "cbc": cbc,
        "flags": flags,
        "hemoglobin": headline("hemoglobin"),
        "wbc_count": headline("wbc"),
        "platelets": headline("platelets"),
        "other_abnormalities": abnormalities,
        "unverified_values": unverified,
        "range_note": note,
    }


def process_blood_report_bytes(file_bytes: bytes, filename: str = "report.jpg") -> Dict[str, Any]:
    """End-to-end processing from bytes: OCR extraction -> Groq JSON structuring -> clinical flags."""
    print(f"\n==================== [OCR PIPELINE] ====================")
    print(f"[OCR] Received document: '{filename}' ({len(file_bytes)/1024:.1f} KB)")
    try:
        print(f"[OCR] Step 1/3: Extracting text via Tesseract OCR...")
        raw_text = extract_text_from_bytes(file_bytes, filename)
        if not raw_text or len(raw_text.strip()) < 5:
            print(f"[OCR] ❌ Error: No readable text detected in document.")
            print(f"=========================================================\n")
            return {"error": "OCR failed to detect any text in the uploaded document."}

        print(f"[OCR] Step 2/3: Structuring CBC values via Groq LLM (openai/gpt-oss-20b)...")
        raw_json = extract_cbc_json(raw_text)

        print(f"[OCR] Step 3/3: Evaluating clinical reference flags...")
        enriched = _enrich_clinical_flags(raw_json)
        enriched["raw_ocr_text_preview"] = raw_text[:300] + ("..." if len(raw_text) > 300 else "")

        pat = enriched.get("patient", {})
        pat_str = f"Name: {pat.get('name') or 'N/A'}, Age: {pat.get('age') or 'N/A'}, Gender: {pat.get('gender') or 'N/A'}"
        print(f"[OCR]   - Patient: {pat_str}")

        hb = enriched.get("hemoglobin")
        wbc = enriched.get("wbc_count")
        plt = enriched.get("platelets")
        hb_str = f"{hb['value']} {hb['unit']} [{hb['flag'].upper()}]" if hb and hb.get("value") is not None else "N/A"
        wbc_str = f"{wbc['value']} {wbc['unit']} [{wbc['flag'].upper()}]" if wbc and wbc.get("value") is not None else "N/A"
        plt_str = f"{plt['value']} {plt['unit']} [{plt['flag'].upper()}]" if plt and plt.get("value") is not None else "N/A"
        print(f"[OCR]   - Key Labs: Hb: {hb_str} | WBC: {wbc_str} | Platelets: {plt_str}")

        if enriched.get("other_abnormalities"):
            print(f"[OCR]   - Abnormalities: {'; '.join(enriched['other_abnormalities'])}")
        else:
            print(f"[OCR]   - Clinical Flags: All key parameters within normal reference ranges.")

        print(f"[OCR] [SUCCESS] CBC Report Processing Complete.")
        print(f"=========================================================\n")
        return enriched
    except Exception as e:
        print(f"[OCR] [ERROR] Pipeline Exception: {str(e)}")
        print(f"=========================================================\n")
        return {"error": f"Blood Report OCR Pipeline Error: {str(e)}"}


def process_blood_report(file_path: str) -> Dict[str, Any]:
    """End-to-end processing from a disk file path."""
    with open(file_path, "rb") as f:
        return process_blood_report_bytes(f.read(), os.path.basename(file_path))


# ==========================================
# CLI / STANDALONE TEST
# ==========================================
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
        print(f"Testing OCR on: {test_file}")
        res = process_blood_report(test_file)
        print("\n=== EXTRACTED CBC RESULT ===")
        print(json.dumps(res, indent=4))
    else:
        print("OCR Pipeline Module ready. Pass a file path to test.")