"""Builds testing/cbc_test_set/: six SYNTHETIC CBC reports with known answers, for testing the blood-report reader.

No real patients or laboratories: every name, number and lab is made up. The six reports differ in what they
test (abnormal pattern, units, printed ranges or not, file type, scan quality):

| file                         | pattern                                   | units / layout                     | file      |
|------------------------------|-------------------------------------------|------------------------------------|-----------|
| a_iron_deficiency_F.pdf      | microcytic anaemia, high platelets        | Indian (cumm, lakhs), ranges       | PDF       |
| b_bacterial_infection_M.png  | leukocytosis, neutrophilia, lymphopenia   | US (x10^3/uL), ranges              | PNG scan  |
| c_thrombocytopenia_SI_M.pdf  | low platelets and WBC, high lymphocytes   | SI (g/L, x10^9/L, L/L), NO ranges  | PDF       |
| d_macrocytic_photo_M.jpg     | macrocytic anaemia, low platelets         | Indian, ranges                     | phone-photo-like JPEG |
| e_polycythemia_M.png         | high Hb/RBC/HCT, eosinophilia             | Indian, ranges                     | PNG scan  |
| f_normal_F.jpg               | all normal                                | Indian, ranges                     | JPEG scan |

truth.json holds, per report, the value each parameter should have after unit normalisation
(Hb g/dL, WBC and platelets /uL, RBC million/uL, HCT %, MCV fL, MCH pg, MCHC %, differential %) and the
expected flag (printed range when shown, otherwise the pipeline's standard adult range).
Run: python testing/make_cbc_test_set.py   (needs PyMuPDF and Pillow)
"""
import io
import json
import random
from pathlib import Path

import fitz
from PIL import Image, ImageFilter, ImageEnhance

OUT = Path(__file__).resolve().parent / "cbc_test_set"

# (label as printed, value as printed, unit as printed, range as printed or None, key, canonical value, expected flag)
REPORTS = {
    "a_iron_deficiency_F.pdf": {
        "lab": "SAMPLE PATHOLOGY CENTRE", "patient": ("Test Patient A", 34, "F"), "style": "indian", "render": "pdf",
        "rows": [
            ("HAEMOGLOBIN", "8.9", "g/dL", "12 - 15", "hemoglobin", 8.9, "low"),
            ("TOTAL LEUKOCYTE COUNT", "7,200", "cumm", "4,000 - 10,000", "wbc", 7200, "normal"),
            ("NEUTROPHILS", "62", "%", "40 - 80", "neutrophils", 62, "normal"),
            ("LYMPHOCYTES", "30", "%", "20 - 40", "lymphocytes", 30, "normal"),
            ("EOSINOPHILS", "3", "%", "1 - 6", "eosinophils", 3, "normal"),
            ("MONOCYTES", "4", "%", "2 - 10", "monocytes", 4, "normal"),
            ("BASOPHILS", "1", "%", "0 - 2", "basophils", 1, "normal"),
            ("PLATELET COUNT", "4.6", "lakhs/cumm", "1.5 - 4.1", "platelets", 460000, "high"),
            ("TOTAL RBC COUNT", "4.1", "million/cumm", "3.8 - 4.8", "rbc", 4.1, "normal"),
            ("HEMATOCRIT (PCV)", "30", "%", "36 - 46", "hematocrit", 30, "low"),
            ("MCV", "68", "fL", "83 - 101", "mcv", 68, "low"),
            ("MCH", "21.7", "pg", "27 - 32", "mch", 21.7, "low"),
            ("MCHC", "29.7", "g/dL", "31.5 - 34.5", "mchc", 29.7, "low"),
        ]},
    "b_bacterial_infection_M.png": {
        "lab": "EXAMPLE CLINICAL LABS", "patient": ("Test Patient B", 52, "M"), "style": "us", "render": "png",
        "rows": [
            ("WBC", "18.5", "x10^3/uL", "4.0 - 11.0", "wbc", 18500, "high"),
            ("Neutrophils", "88", "%", "40 - 80", "neutrophils", 88, "high"),
            ("Lymphocytes", "8", "%", "20 - 40", "lymphocytes", 8, "low"),
            ("Monocytes", "3", "%", "2 - 10", "monocytes", 3, "normal"),
            ("Eosinophils", "1", "%", "1 - 6", "eosinophils", 1, "normal"),
            ("Basophils", "0", "%", "0 - 2", "basophils", 0, "normal"),
            ("Hemoglobin", "14.2", "g/dL", "13.0 - 17.0", "hemoglobin", 14.2, "normal"),
            ("RBC", "4.9", "x10^6/uL", "4.5 - 5.5", "rbc", 4.9, "normal"),
            ("Hematocrit", "43", "%", "40 - 50", "hematocrit", 43, "normal"),
            ("MCV", "88", "fL", "83 - 101", "mcv", 88, "normal"),
            ("MCH", "29", "pg", "27 - 32", "mch", 29, "normal"),
            ("MCHC", "33", "g/dL", "31.5 - 34.5", "mchc", 33, "normal"),
            ("Platelets", "310", "x10^3/uL", "150 - 450", "platelets", 310000, "normal"),
        ]},
    "c_thrombocytopenia_SI_M.pdf": {
        "lab": "FICTIONAL HOSPITAL HAEMATOLOGY", "patient": ("Test Patient C", 29, "M"), "style": "si", "render": "pdf",
        "rows": [
            ("Haemoglobin", "132", "g/L", None, "hemoglobin", 13.2, "normal"),
            ("White cell count", "3.1", "x10^9/L", None, "wbc", 3100, "low"),
            ("Platelet count", "42", "x10^9/L", None, "platelets", 42000, "low"),
            ("Red cell count", "4.6", "x10^12/L", None, "rbc", 4.6, "normal"),
            ("Haematocrit", "0.44", "L/L", None, "hematocrit", 44, "normal"),
            ("MCV", "87", "fL", None, "mcv", 87, "normal"),
            ("MCH", "28.7", "pg", None, "mch", 28.7, "normal"),
            ("MCHC", "330", "g/L", None, "mchc", 33.0, "normal"),
            ("Neutrophils", "45", "%", None, "neutrophils", 45, "normal"),
            ("Lymphocytes", "42", "%", None, "lymphocytes", 42, "high"),
            ("Monocytes", "9", "%", None, "monocytes", 9, "normal"),
            ("Eosinophils", "3", "%", None, "eosinophils", 3, "normal"),
            ("Basophils", "1", "%", None, "basophils", 1, "normal"),
        ]},
    "d_macrocytic_photo_M.jpg": {
        "lab": "DEMO DIAGNOSTICS", "patient": ("Test Patient D", 67, "M"), "style": "indian", "render": "photo",
        "rows": [
            ("HEMOGLOBIN", "10.1", "g/dL", "13 - 17", "hemoglobin", 10.1, "low"),
            ("TOTAL RBC COUNT", "2.9", "million/cumm", "4.5 - 5.5", "rbc", 2.9, "low"),
            ("HEMATOCRIT (HCT)", "31.5", "%", "40 - 50", "hematocrit", 31.5, "low"),
            ("MCV", "108.6", "fL", "83 - 101", "mcv", 108.6, "high"),
            ("MCH", "34.8", "pg", "27 - 32", "mch", 34.8, "high"),
            ("MCHC", "32.1", "%", "31.5 - 34.5", "mchc", 32.1, "normal"),
            ("TOTAL LEUKOCYTE COUNT", "4,100", "cumm", "4,000 - 10,000", "wbc", 4100, "normal"),
            ("NEUTROPHILS", "55", "%", "40 - 80", "neutrophils", 55, "normal"),
            ("LYMPHOCYTES", "35", "%", "20 - 40", "lymphocytes", 35, "normal"),
            ("EOSINOPHILS", "2", "%", "1 - 6", "eosinophils", 2, "normal"),
            ("MONOCYTES", "7", "%", "2 - 10", "monocytes", 7, "normal"),
            ("BASOPHILS", "1", "%", "0 - 2", "basophils", 1, "normal"),
            ("PLATELET COUNT", "1.3", "lakhs/cumm", "1.5 - 4.1", "platelets", 130000, "low"),
        ]},
    "e_polycythemia_M.png": {
        "lab": "SAMPLE PATHOLOGY CENTRE", "patient": ("Test Patient E", 45, "M"), "style": "indian", "render": "png",
        "rows": [
            ("HAEMOGLOBIN", "19.2", "g/dL", "13 - 17", "hemoglobin", 19.2, "high"),
            ("TOTAL RBC COUNT", "6.4", "million/cumm", "4.5 - 5.5", "rbc", 6.4, "high"),
            ("HEMATOCRIT (PCV)", "57", "%", "40 - 50", "hematocrit", 57, "high"),
            ("MCV", "89", "fL", "83 - 101", "mcv", 89, "normal"),
            ("MCH", "30", "pg", "27 - 32", "mch", 30, "normal"),
            ("MCHC", "33.7", "g/dL", "31.5 - 34.5", "mchc", 33.7, "normal"),
            ("TOTAL LEUKOCYTE COUNT", "9,800", "cumm", "4,000 - 10,000", "wbc", 9800, "normal"),
            ("NEUTROPHILS", "60", "%", "40 - 80", "neutrophils", 60, "normal"),
            ("LYMPHOCYTES", "25", "%", "20 - 40", "lymphocytes", 25, "normal"),
            ("EOSINOPHILS", "9", "%", "1 - 6", "eosinophils", 9, "high"),
            ("MONOCYTES", "5", "%", "2 - 10", "monocytes", 5, "normal"),
            ("BASOPHILS", "1", "%", "0 - 2", "basophils", 1, "normal"),
            ("PLATELET COUNT", "2.9", "lakhs/cumm", "1.5 - 4.1", "platelets", 290000, "normal"),
        ]},
    "f_normal_F.jpg": {
        "lab": "EXAMPLE CLINICAL LABS", "patient": ("Test Patient F", 26, "F"), "style": "indian", "render": "jpg",
        "rows": [
            ("HEMOGLOBIN", "13.1", "g/dL", "12 - 15", "hemoglobin", 13.1, "normal"),
            ("TOTAL RBC COUNT", "4.4", "million/cumm", "3.8 - 4.8", "rbc", 4.4, "normal"),
            ("HEMATOCRIT (HCT)", "39.5", "%", "36 - 46", "hematocrit", 39.5, "normal"),
            ("MCV", "89.8", "fL", "83 - 101", "mcv", 89.8, "normal"),
            ("MCH", "29.8", "pg", "27 - 32", "mch", 29.8, "normal"),
            ("MCHC", "33.2", "%", "31.5 - 34.5", "mchc", 33.2, "normal"),
            ("TOTAL LEUKOCYTE COUNT", "6,300", "cumm", "4,000 - 10,000", "wbc", 6300, "normal"),
            ("NEUTROPHILS", "58", "%", "40 - 80", "neutrophils", 58, "normal"),
            ("LYMPHOCYTES", "32", "%", "20 - 40", "lymphocytes", 32, "normal"),
            ("EOSINOPHILS", "3", "%", "1 - 6", "eosinophils", 3, "normal"),
            ("MONOCYTES", "6", "%", "2 - 10", "monocytes", 6, "normal"),
            ("BASOPHILS", "1", "%", "0 - 2", "basophils", 1, "normal"),
            ("PLATELET COUNT", "2.65", "lakhs/cumm", "1.5 - 4.1", "platelets", 265000, "normal"),
        ]},
}


def html_for(rep):
    name, age, sex = rep["patient"]
    si = rep["style"] == "si"
    head = ("<tr><td><b>Test</b></td><td><b>Result</b></td><td><b>Units</b></td></tr>" if si else
            "<tr><td><b>TEST</b></td><td><b>RESULT</b></td><td><b>UNIT</b></td><td><b>REFERENCE RANGE</b></td></tr>")
    body = "\n".join(
        f"<tr><td>{lab}</td><td>{val}</td><td>{unit}</td></tr>" if si else
        f"<tr><td>{lab}</td><td>{val}</td><td>{unit}</td><td>{ref}</td></tr>"
        for lab, val, unit, ref, *_ in rep["rows"])
    sex_word = {"M": "Male", "F": "Female"}[sex]
    return f"""
<p style="text-align:center;font-size:15px"><b>{rep['lab']}</b></p>
<p style="text-align:center;font-size:9px">SYNTHETIC TEST REPORT - made-up data for software testing, not a real patient or laboratory</p>
<table style="font-size:10px;width:100%">
<tr><td>Patient: {name}</td><td>Sample ID: SYN-{random.randint(1000, 9999)}</td></tr>
<tr><td>Age / Sex: {age} Years / {sex_word}</td><td>Collected: 03/12/2026</td></tr>
</table>
<p style="text-align:center;font-size:12px"><b>COMPLETE BLOOD COUNT</b></p>
<table style="font-size:10px;width:100%">{head}
{body}
</table>
<p style="font-size:9px">{'Reference intervals available on request.' if si else 'Values outside the reference range should be correlated clinically.'}</p>
<p style="text-align:center;font-size:9px">*** End of report ***</p>
"""


def pdf_bytes(html):
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    rect = fitz.paper_rect("a4")
    story, more = fitz.Story(html=html), True
    while more:
        dev = writer.begin_page(rect)
        more, _ = story.place(rect + (50, 50, -50, -50))
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()


def to_image(pdf, dpi):
    pix = fitz.open("pdf", pdf)[0].get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def photo_effect(img, seed=7):
    """Phone-photo-like degradation: slight rotation, warm tint, uneven light, blur, noise, JPEG compression."""
    rnd = random.Random(seed)
    img = img.rotate(2.5, expand=True, fillcolor=(205, 200, 190), resample=Image.BICUBIC)
    img = ImageEnhance.Color(Image.blend(img, Image.new("RGB", img.size, (230, 215, 190)), 0.15)).enhance(0.9)
    w, h = img.size
    shade = Image.linear_gradient("L").resize((w, h)).point(lambda v: 255 - v // 4)
    img = Image.composite(img, Image.new("RGB", img.size, (120, 115, 105)), shade)
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    px = img.load()
    for _ in range(w * h // 60):
        x, y = rnd.randrange(w), rnd.randrange(h)
        v = rnd.randint(-40, 40)
        r, g, b = px[x, y]
        px[x, y] = (max(0, min(255, r + v)), max(0, min(255, g + v)), max(0, min(255, b + v)))
    return img


def build():
    random.seed(1)
    OUT.mkdir(exist_ok=True)
    truth = {}
    for fname, rep in REPORTS.items():
        pdf = pdf_bytes(html_for(rep))
        path = OUT / fname
        if rep["render"] == "pdf":
            path.write_bytes(pdf)
        elif rep["render"] == "png":
            to_image(pdf, 200).save(path)
        elif rep["render"] == "jpg":
            to_image(pdf, 150).save(path, quality=85)
        else:  # photo
            photo_effect(to_image(pdf, 170)).save(path, quality=60)
        truth[fname] = {"sex": rep["patient"][2], "age": rep["patient"][1],
                        "values": {key: {"value": v, "flag": f} for *_, key, v, f in rep["rows"]}}
        print("wrote", path)
    (OUT / "truth.json").write_text(json.dumps(truth, indent=1))


if __name__ == "__main__":
    build()
