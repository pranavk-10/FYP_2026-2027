"""Builds testing/cbc-report-format.pdf: a synthetic CBC report for demos and OCR tests.

All names and IDs are made up. The values reproduce a typical adult CBC with a few
out-of-range results (low lymphocytes and monocytes, high MCHC) so the flags can be tested.
Run: python testing/make_sample_cbc.py   (needs PyMuPDF)
"""
from pathlib import Path
import shutil
import fitz

HERE = Path(__file__).resolve().parent
OUT = HERE / "cbc-report-format.pdf"
FRONTEND_COPY = HERE.parent / "frontend" / "public" / "samples" / "sample1" / "cbc-report-format.pdf"

# (test, value, unit, reference range as printed, flag)
ROWS = [
    ("HEMOGLOBIN", "15", "g/dL", "13 - 17", ""),
    ("TOTAL LEUKOCYTE COUNT", "5,100", "cumm", "4,800 - 10,800", ""),
    ("DIFFERENTIAL LEUCOCYTE COUNT", None, None, None, None),
    ("NEUTROPHILS", "79", "%", "40 - 80", ""),
    ("LYMPHOCYTES", "18", "%", "20 - 40", "L"),
    ("EOSINOPHILS", "1", "%", "1 - 6", ""),
    ("MONOCYTES", "1", "%", "2 - 10", "L"),
    ("BASOPHILS", "1", "%", "0 - 2", ""),
    ("PLATELET COUNT", "3.5", "lakhs/cumm", "1.5 - 4.1", ""),
    ("TOTAL RBC COUNT", "5", "million/cumm", "4.5 - 5.5", ""),
    ("HEMATOCRIT (HCT)", "42", "%", "40 - 50", ""),
    ("MEAN CORPUSCULAR VOLUME (MCV)", "84.0", "fL", "83 - 101", ""),
    ("MEAN CELL HAEMOGLOBIN (MCH)", "30.0", "pg", "27 - 32", ""),
    ("MEAN CELL HAEMOGLOBIN CONC. (MCHC)", "35.7", "%", "31.5 - 34.5", "H"),
]


def table_rows():
    out = []
    for test, value, unit, ref, flag in ROWS:
        if value is None:
            out.append(f'<tr><td colspan="5"><b>{test}</b></td></tr>')
        else:
            out.append(f"<tr><td>{test}</td><td><b>{flag}</b></td><td>{value}</td><td>{unit}</td><td>{ref}</td></tr>")
    return "\n".join(out)


HTML = f"""
<p style="text-align:center;font-size:15px"><b>DEMO DIAGNOSTICS LABORATORY</b></p>
<p style="text-align:center;font-size:9px">SYNTHETIC SAMPLE REPORT - generated for software testing, not a real patient or laboratory</p>
<table style="font-size:10px;width:100%">
<tr><td>Patient name: Sample Patient</td><td>Reg. no.: TEST-0001</td></tr>
<tr><td>Age / Sex: 27 YRS / M</td><td>Reported on: 01/12/2026</td></tr>
</table>
<p style="text-align:center;font-size:12px"><b>HAEMATOLOGY - COMPLETE BLOOD COUNT (CBC)</b></p>
<table style="font-size:10px;width:100%">
<tr><td><b>TEST</b></td><td><b>FLAG</b></td><td><b>VALUE</b></td><td><b>UNIT</b></td><td><b>REFERENCE</b></td></tr>
{table_rows()}
</table>
<p style="font-size:9px">H = above reference range, L = below reference range.</p>
<p style="font-size:9px">This document contains no real patient data. All names and numbers are made up for testing the OCR pipeline.</p>
<p style="text-align:center;font-size:9px">~~~ End of report ~~~</p>
"""


def build():
    story = fitz.Story(html=HTML)
    writer = fitz.DocumentWriter(str(OUT))
    page_rect = fitz.paper_rect("a4")
    where = page_rect + (50, 50, -50, -50)
    more = True
    while more:
        device = writer.begin_page(page_rect)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()
    shutil.copyfile(OUT, FRONTEND_COPY)
    print("wrote", OUT, "and", FRONTEND_COPY)


if __name__ == "__main__":
    build()
