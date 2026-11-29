# PlantDoc — experimental plant disease classifier

Flask + PyTorch EfficientNet-B3 application for 38 plant/condition classes across 14 species (26 disease classes and 12 healthy classes).

## Security action required

Two Kaggle API keys were previously committed. Revoke them in Kaggle, even after merging their deletion. A GitHub token was also embedded in this checkout's remote URL; revoke that token in GitHub. The remote now uses a clean HTTPS URL, and local Kaggle files are ignored and untracked. Existing Git history still contains the Kaggle credentials. After revocation, coordinate any history cleanup with collaborators; do not blindly force-push.

## Run locally

Use Python 3.11. The existing Windows environment is `plantdisease`:

```powershell
conda activate plantdisease
cd E:\PlantDisease
python app.py
```

Open http://127.0.0.1:5000. For a new environment:

```sh
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install -r requirements.txt
python app.py
```

Direct dependencies are pinned to the local environment's versions. A clean Linux installation must still pass CI before release; this is not a complete transitive lockfile. `grad-cam` requires `opencv-python`, so do not also install the headless distribution into the same environment.

The model downloads on the first readiness check or prediction. Revision is fixed in `inference.py` to `bdd5d0dd60af6f4970a04ef62b3e173c2d4d98af`. Set `MODEL_PATH` to a trusted local checkpoint to avoid downloads. `torch.load` uses `weights_only=True`, and the checkpoint's label mapping is checked against the application's mapping. Image preprocessing matches the notebook: resize shortest edge to 256, center crop 224, then ImageNet normalization. The displayed image and heatmap use that same crop.

## Configuration

Set environment variables in your shell or hosting dashboard. `.env.example` is a reference; the app does not load `.env` files automatically.

- `PORT`: development server port, default 5000; Gunicorn default 8000.
- `MODEL_PATH`: optional trusted local checkpoint path.
- `TORCH_NUM_THREADS`: default 2.
- `CONFIDENCE_THRESHOLD`: default 0.70.
- `CONFIDENCE_MARGIN`: default 0.15 between the top two probabilities.

Confidence defaults are provisional, not calibrated guarantees. They withhold disease-specific advice on uncertain results; they do **not** reliably detect unrelated images or unsupported plants. This requires additional data and evaluation, and potentially a separate rejection model. This project is an experimental demo, not a validated diagnostic service. Grad-CAM shows model attention, not confirmed disease boundaries. The notebook's validation accuracy is not a measurement of field-photo accuracy.

## Tests

```sh
python -m unittest discover -s tests -v
```

For real-model tests, set `RUN_MODEL_TESTS=1`. To test using an already cached model without network access, also set `HF_HUB_OFFLINE=1`.

```powershell
$env:RUN_MODEL_TESTS='1'
$env:HF_HUB_OFFLINE='1'
python -m unittest discover -s tests -v
node tests/test_frontend.cjs
```

Model tests use synthetic images to verify execution, preprocessing, output format, uncertainty handling, and Grad-CAM hook cleanup. They do not measure classification accuracy. A release also needs labeled real leaf images, unsupported-input tests, and latency/memory measurements on the actual host.

## Linux deployment

The Procfile runs `gunicorn -c gunicorn.conf.py app:app`: one process and two threads, with only one prediction at a time. Concurrent prediction requests receive HTTP 429. Configure the platform's health check to `/readyz` so traffic starts after model loading; `/healthz` checks only the HTTP process. Allow time for the initial model download and load. Use HTTPS at the hosting platform or reverse proxy.

For Render, select Python 3.11, use `pip install -r requirements.txt` as the build command and the Procfile command as the start command. Ensure the Linux image includes OpenCV's system libraries (commonly `libgl1` and `libglib2.0-0` on Debian-based systems). Check the platform build and startup logs before exposing the service. For a CPU-only host, install the matching torch/torchvision CPU wheels using PyTorch's official CPU package index before installing the requirements. This Windows checkout has not validated a clean Linux build or a hosting plan's available RAM.

Uploads accept JPEG/PNG up to 10 MB and 16 megapixels. API errors are JSON, invalid images are rejected, and uploads are not written to disk. Low-confidence results withhold treatment, while heatmap failures do not discard otherwise valid predictions.

## Before public release

1. Revoke exposed Kaggle and GitHub credentials; merge the untracking changes.
2. Pass clean Linux CI and run `/readyz` and `/predict` on the intended host.
3. Evaluate labeled field photos and unrelated images; calibrate rejection thresholds.
4. Review treatment and government-policy content against current authoritative sources. Those content claims were not verified by the code fixes.
5. Add a license if you want to publish under one; no license grant is implied here.
