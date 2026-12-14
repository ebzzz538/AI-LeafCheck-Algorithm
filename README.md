# LeafCheck

Tomato leaf screening with image quality checks, uncertainty handling, and occlusion explanations. Built and evaluated on a selected PlantVillage subset. All measured results are in `results/metrics.json`; this is a benchmark prototype and has not been validated in Indian fields.

## Run the finished app

Use Python 3.12. Open a terminal **inside this extracted LeafCheck folder**:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Or on macOS / Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8765** in your browser. Try a held-out example, or upload one tomato leaf photo. The trained model is included; you do not need to retrain or download data to use the app. Inference runs on your computer, with no paid API, account, or GPU. Initial dependency installation needs Internet. Uploaded images are processed in memory and are not saved. Stop the server with Ctrl+C.

## Read these first

- `FORM_ANSWERS.md`: exact project-related responses for the Google Form, including a sub-300-word abstract. Personal details are intentionally omitted. Nothing has been submitted.
- `report.html`: standalone report with embedded charts; open directly in a browser. Use Print → Save as PDF if a PDF is required.
- `VIVA.md`: short explanations and likely questions.
- `Walkthrough.ipynb`: a notebook for inspecting the supplied data, reproducing training, and understanding inference.
- `results/verification.json`: recorded functional checks of the finished app and model.

Model, data-integrity, explanation, quality-gate, uncertainty-path, and request-handler checks passed. The execution sandbox blocked local client sockets, so full browser/server integration was not verified here; request handlers were exercised with memory streams instead. Run the app locally to check it in your own browser before presenting.

## Actual results

| Method / condition | Held-out accuracy |
|---|---:|
| Color + LBP texture random forest baseline | 89.11% |
| Frozen MobileNetV2 + logistic regression | 96.04% |
| Dimmed test photos (brightness ×0.55) | 96.04% |
| Brightened test photos (brightness ×1.45) | 95.38% |
| Gaussian-blurred test photos (radius 2) | 67.99% |

The 303 test images are separate from 901 training and 300 validation images. Two decoded duplicates were removed from 1,506 downloaded images. Group overlap is zero for the available leaf map plus normalized fallback identifiers; missing metadata means independence is not guaranteed for every physical leaf.

The combined quality and score gate accepts 289/303 clean test photos (95.38% coverage), with 95.85% accuracy among accepted photos. It requests a retake for all 303 photos in the synthetic blur test. **The gate did not improve clean-test accuracy**; its measured benefit here is rejecting the heavily blurred photos. There is no evidence yet that this transfers to field photos.

## Reproduce the experiment

The supplied archive contains the selected original images, official split manifests, author leaf map, selection records, source commit, SHA-256 checksums, feature cache, and trained parameters.

```bash
python download_data.py
python train.py
python verify.py
```

`download_data.py` skips existing files and verifies retained-image checksums. `train.py` uses the feature cache if the manifest is unchanged. To recompute embeddings, move `data/features.npz` out of the folder, then rerun. Training writes fresh metrics and charts. For exact recreation of sample selection from the included official manifests:

```bash
python prepare_data.py
python download_data.py
python train.py
```

`feature_graph.py` explains how the original pretrained model was changed to expose the pooled 1,280-dimensional representation. The shipped `models/features.onnx` already contains this change. `models/backbone.json` records the original weight URL. If reconstructing the backbone, download that file to `models/mobilenetv2-original.onnx` and run `python feature_graph.py`.

## Architecture and files

`Pillow preprocessing → frozen MobileNetV2 features → training-only standardization → multinomial logistic regression → temperature scaling → photo-quality / score gate`.

- `core.py`: preprocessing, ONNX inference, quality checks, prediction, sensitivity explanations.
- `train.py`: baseline, validation selection, calibration, test evaluation, stress tests, plots.
- `app.py` + `web/index.html`: local upload interface and API.
- `models/classifier.npz`: numeric classifier parameters; no pickled model required.
- `data/manifest.csv`: each retained image, label, split, group, path, and checksum.
- `results/test_predictions.csv`: image-level clean-test predictions.
- `SOURCES.md`: original dataset, model, paper, documentation, licenses, and code assistance disclosure.

## Scope

Only tomato healthy / early blight / late blight are supported. Crop cultivar and Indian state/district are not available in the source metadata. No local agricultural data was collected. A user confirmation does not constitute automatic crop verification. Other crops, other diseases, nutrient deficiencies, pests, or complex backgrounds can produce confident mistakes. Occlusion maps show model sensitivity, not lesion segmentation or disease severity. No pesticide or treatment recommendation is generated. The project combines established methods for an undergraduate demonstration; it does not claim a new disease-detection algorithm.
