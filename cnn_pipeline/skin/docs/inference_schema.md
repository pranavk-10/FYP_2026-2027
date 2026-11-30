# Skin inference output contract (model v2)

```python
from cnn_pipeline.skin import predict_skin, load_skin_model
result = predict_skin('patient_lesion.jpg', device='cpu')          # path, PIL.Image or bytes
result = predict_skin(img_bytes, gradcam=True)                    # adds a Grad-CAM heatmap
```

`predict_skin(image_input, model_path=None, device=None, gradcam=False)`. `load_skin_model(model_path=None, device=None)` returns `(model, device)` and caches the model.

Weights: `weights/skin_v2_deploy.pth` (or the path in `SKIN_V2_WEIGHTS`). This single file holds the fp16 ResNet18 weights plus the class list, preprocessing settings, temperature, thresholds, referral rules and test metrics, so deployment uses exactly the fitted values. `weights/model_ham10000_v2.pth` is the full training checkpoint and is not needed at run time.

| Field | Meaning |
|---|---|
| `modality` | `"dermoscopy"` |
| `prediction.primary_diagnosis` | Top class label; suffixed "(below decision threshold - needs clinical correlation)" when it is not detected |
| `prediction.raw_class` | Code of the top class |
| `prediction.probability` / `calibrated_probability` | Softmax / temperature-scaled softmax of the top class |
| `prediction.malignancy_score` | Sum of calibrated melanoma + BCC + AKIEC probabilities |
| `prediction.findings` | All seven classes, sorted by calibrated probability, each with `threshold`, `watch_threshold`, `risk_tier`, `malignant` |
| `prediction.detected_conditions` / `watchlist_conditions` | Labels in each tier |
| `prediction.abstain` / `abstain_reason` | Referral flag and reason |
| `prediction.risk_summary` | Tier counts and `overall_risk` (high / moderate / low) |
| `risk_tiers`, `differential` | Same entries grouped by tier / sorted |
| `evidence.positive_findings` | `[DETECTED]` and `[WATCHLIST]` lines (class-level wording only) |
| `evidence.negative_findings` | `[REFER]` line first when referred, malignancy score, unlikely classes, limitation note |
| `explainability` | Grad-CAM on `resnet18.layer4`; `heatmap_png_base64` only when `gradcam=True` |
| `model_info` | Version `skin-v2-resnet18`, classes, temperature, thresholds, test metrics, training description |

**Tiers** (calibrated probability `p`): detected if `p >= threshold` (best one-vs-rest F1 on validation); watch-list if `p >= watch_threshold` (for melanoma, BCC and AKIEC set for 90% validation sensitivity); otherwise unlikely.

**Referral**: top probability below 0.50, top-two margin below 0.10, or any malignant class other than the top one on the watch-list.

Preprocessing: RGB, bilinear resize to 224x224, ImageNet mean `[.485,.456,.406]` and std `[.229,.224,.225]`. Class order: `akiec, bcc, bkl, df, mel, nv, vasc`. The model scores the whole image; it does not detect dermoscopic structures and is not validated on non-dermoscopic phone photos.
