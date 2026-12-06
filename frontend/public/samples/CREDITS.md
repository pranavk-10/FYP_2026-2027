# Sample cases: sources and licences

The three demo cases in the app ("Load sample: Sample 1 / 2 / 3"). Each combines files from **different people**;
a sample is a demonstration of the pipeline, not one patient. Blood reports are synthetic (made-up names and
values, see `testing/make_sample_cbc.py` and `testing/make_cbc_test_set.py`).

Samples 2 and 3 use only images the models had not been trained on: ISIC images come from BCN20000
(Hospital Clinic Barcelona), not from HAM10000 (the skin model's training set); ECGs and the chest X-ray are
from Wikimedia Commons, not from PTB-XL/GenECG or NIH ChestX-ray14.

## Sample 1: cardiac

| File | Source |
|---|---|
| `sample1/ecg.jpg`, `xray.jpeg`, `skin.jpeg` | Project test files (`testing/`) |
| `sample1/cbc-report-format.pdf` | Synthetic, `testing/make_sample_cbc.py` |

## Sample 2: conduction disturbance and skin cancer

| File | Source | Author | Licence |
|---|---|---|---|
| `sample2/ecg_rbbb.jpg` | [Wikimedia Commons: E000577 (CardioNetworks ECGpedia)](https://commons.wikimedia.org/wiki/File:E000577_(CardioNetworks_ECGpedia).jpg), "RBBB and possible LPHB" | Michael Rosengarten, BEng, MD (McGill) | CC BY-SA 3.0 |
| `sample2/xray_normal.jpg` | [Wikimedia Commons: Normal posteroanterior (PA) chest radiograph](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg) | Mikael Häggström | CC0 |
| `sample2/skin_bcc.jpg` | ISIC Archive, ISIC_0053472 (BCN20000), basal cell carcinoma | Hospital Clínic de Barcelona | CC BY-NC |
| `sample2/cbc_infection.png` | Synthetic, `testing/make_cbc_test_set.py` (report b) | – | – |

## Sample 3: heart strain

| File | Source | Author | Licence |
|---|---|---|---|
| `sample3/ecg_lvh.jpg` | [Wikimedia Commons: Left ventricular hypertrophy with secondary repolarization](https://commons.wikimedia.org/wiki/File:Left_ventricular_hypertrophy_with_secondary_repolarization.jpg) | James Heilman, MD | CC BY-SA 4.0 |
| `sample3/xray_normal.jpg` | Same normal chest radiograph as Sample 2 | Mikael Häggström | CC0 |
| `sample3/skin_nevus.jpg` | ISIC Archive, ISIC_0053453 (BCN20000), nevus | Hospital Clínic de Barcelona | CC BY-NC |
| `sample3/cbc_polycythemia.png` | Synthetic, `testing/make_cbc_test_set.py` (report e) | – | – |

Images were downscaled to at most 1,600 px wide where the original was larger. CC BY-NC and CC BY-SA images are
used for non-commercial academic demonstration with attribution as above.
