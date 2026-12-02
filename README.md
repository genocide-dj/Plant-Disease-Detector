# 🌿 PlantDoc — Plant Disease Detection

PlantDoc is an experimental plant-health application built with **PyTorch, EfficientNet-B3, Streamlit, and Flask**. It classifies leaf images into **38 plant-condition classes across 14 plant species**, with top-three predictions, uncertainty handling, and Grad-CAM visualizations.

## Live Demo

**[Launch PlantDoc](https://plant-disease-detector-aman.streamlit.app/)**

The multipage application is deployed on **Streamlit Community Cloud**. The repository also includes a Flask interface and prediction API for local use or separate hosting.

> **Experimental use:** Real-world diagnostic accuracy has not been established. Predictions and treatment information should be reviewed by an agricultural expert before action. A high model score does not guarantee a correct diagnosis.

## Features

- **Leaf image analysis:** EfficientNet-B3 classification across 38 plant-condition classes, including 26 disease classes and 12 healthy classes.
- **Top-three predictions:** Displays the most likely conditions and their model scores.
- **Uncertainty handling:** Withholds disease-specific treatment advice when confidence or the gap between the top two scores is insufficient.
- **Grad-CAM heatmaps:** Shows image regions influencing accepted predictions, when heatmap generation succeeds.
- **Plant encyclopedia:** Symptoms, causes, treatment, and prevention information for supported conditions.
- **Government policies:** Farming scheme information, category filtering, and helplines from the project's reference content.
- **Upload validation:** Accepts JPEG and PNG images, with server-side file-size and image-dimension limits.

### Streamlit Pages

| Page | Purpose |
| --- | --- |
| Home | Project overview, supported plants, and navigation |
| Detect Disease | Image upload, model suggestions, and available heatmaps |
| Plant Encyclopedia | Browse all supported plants |
| Plant Details | Explore conditions associated with a selected plant |
| Government Policies | Browse farming schemes and helpline information |

### Supported Plants

Apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry, and tomato.

## Model and Evaluation

| Property | Details |
| --- | --- |
| Architecture | EfficientNet-B3 |
| Framework | PyTorch + timm |
| Dataset | [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset), approximately 87,900 images across training and validation splits |
| Model input | 224 × 224 RGB crop |
| Preprocessing | Resize shortest edge to 256, center crop to 224, and apply ImageNet normalization |
| Model hosting | [Hugging Face model repository](https://huggingface.co/iAmantripathi/plant-disease-detector) |
| Pinned model revision | `bdd5d0dd60af6f4970a04ef62b3e173c2d4d98af` |

### Validation Sample Results

The saved model was evaluated on **760 images sampled from the existing validation split**, using 20 images per class and random seed `20261129`. One validation directory root was used to avoid sampling both copies present in the downloaded archive.

| Measure | Result |
| --- | --- |
| Correct top-one predictions | **757 / 760 — 99.61%** |
| Correct label among top three | **759 / 760 — 99.87%** |
| Results accepted by the confidence checks | **754 / 760** |
| Correct among accepted results | **754 / 754** |
| Results marked uncertain | **6**, including all three incorrect top-one predictions |

These are results from a **small, class-balanced validation sample**, not a full validation run or an independent held-out field-photo test. The augmented dataset may contain related images derived from the same source leaf. The results do not establish real-world accuracy or guarantee that accepted predictions will always be correct.

## Project Structure

```text
Plant-Disease-Detector/
├── streamlit_app.py                   # Multipage Streamlit interface
├── app.py                             # Flask routes and upload validation
├── inference.py                       # Model loading, inference, and Grad-CAM
├── diseases.py                        # Plant and condition reference information
├── class_indices.json                 # Model output labels
├── requirements.txt                   # Python dependencies and CPU PyTorch versions
├── packages.txt                       # Linux libraries for cloud deployment
├── .env.example                       # Environment configuration reference
├── gunicorn.conf.py                   # Flask production server configuration
├── Procfile                           # Flask deployment start command
├── templates/
│   ├── home.html                      # Flask home and upload interface
│   ├── plant.html                     # Flask plant details
│   ├── policies.html                  # Policy content reused by Streamlit
│   └── index.html                     # Legacy template
├── static/app.js                      # Flask frontend interactions
├── tests/
│   ├── test_app.py                     # Python API and model integration tests
│   └── test_frontend.cjs               # JavaScript frontend behavior checks
├── .github/workflows/tests.yml        # GitHub Actions CI
└── PlantDiseaseDetector_Training.ipynb # Training notebook
```

## Run Locally

Use **Python 3.11**. Node.js is required only for the JavaScript checks.

```bash
git clone https://github.com/genocide-dj/Plant-Disease-Detector.git
cd Plant-Disease-Detector
python -m venv .venv
```

Activate the environment using the command appropriate for your terminal:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The requirements select CPU-only PyTorch wheels for the Windows/Linux deployment setup. macOS users may need platform-appropriate PyTorch versions instead of the `+cpu` wheel pins. On Debian-based Linux, OpenCV also requires the system libraries listed in `packages.txt`.

### Streamlit Interface

```bash
python -m streamlit run streamlit_app.py
```

Open [localhost:8501](http://localhost:8501). Keep the `templates` folder: Streamlit reads the government-policy content from `templates/policies.html`.

### Flask Interface

```bash
python app.py
```

Open [localhost:5000](http://localhost:5000).

The model is downloaded on the first prediction, or on the first Flask readiness check. Subsequent Streamlit predictions reuse a cached model resource. Initial model loading may take longer than later predictions.

## Run with Docker

Docker Desktop must be running with Linux containers. Run these commands from the repository root:

```powershell
docker build -t plantdoc:local .
docker run --rm --name plantdoc -p 127.0.0.1:8502:8501 plantdoc:local
```

Open [localhost:8502](http://localhost:8502) and keep the terminal running. Press Ctrl+C to stop the container. The image remains available for the next run. The port binding restricts access to this computer; this is a local Docker deployment, separate from the public Streamlit Community Cloud demo.

The image uses Python 3.11, CPU-only PyTorch, and a non-root `plantdoc` user. It downloads the pinned public model at build time, sets `MODEL_PATH` to the packaged checkpoint, and disables Hugging Face network access at runtime. Building requires internet access and sufficient disk space for dependencies, the model, and build layers.

The `.dockerignore` allowlist excludes local credentials, dataset archives, Git history, and other files not needed by the application. A Docker health check probes Streamlit's `/_stcore/health` endpoint; it checks the web server, not prediction accuracy or model readiness.

### Test the Docker image

Run the Python API and real-model integration tests without network access:

```powershell
docker run --rm --network none -e RUN_MODEL_TESTS=1 plantdoc:local python -m unittest discover -s tests -v
```

This enables all 13 Python tests, including model inference, uncertainty handling, and Grad-CAM hook cleanup. JavaScript frontend checks run separately in the existing GitHub Actions workflow; Node.js is not included in the runtime image.

The maintainer has verified local container startup and a leaf-image prediction. Automated test results should be checked separately with the command above; a successful prediction does not establish classification accuracy.

## Configuration

Set configuration values as environment variables. `.env.example` is a reference file; the application does not automatically load `.env` files.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | Download the pinned model | Optional path to a trusted local checkpoint |
| `TORCH_NUM_THREADS` | `2` | CPU threads used by PyTorch |
| `CONFIDENCE_THRESHOLD` | `0.70` | Minimum top-one probability for an accepted result |
| `CONFIDENCE_MARGIN` | `0.15` | Minimum probability gap between the top two predictions |
| `PORT` | Flask: `5000`; Gunicorn: `8000` | Flask server port; hosting platforms can override it |

The confidence thresholds are provisional and have not been calibrated for field photos. They do not reliably identify unrelated objects or unsupported plants.

Model loading uses `weights_only=True`, checks the checkpoint's label mapping, and uses a fixed Hugging Face revision. The displayed image crop and heatmap align with the image passed to the model.

## Automated Testing

The project includes **13 Python tests using `unittest`**, plus JavaScript frontend checks. Coverage includes valid and invalid uploads, file-size and pixel limits, missing files, concurrent requests, sanitized errors, model unavailability, uncertainty handling, and repeated Grad-CAM hook cleanup.

Run the API tests:

```bash
python -m unittest discover -s tests -v
```

Three real-model integration tests are skipped unless `RUN_MODEL_TESTS=1` is set. To include them in PowerShell:

```powershell
$env:RUN_MODEL_TESTS = "1"
python -m unittest discover -s tests -v
```

If the pinned model is already cached, set `HF_HUB_OFFLINE=1` to run without model-download requests. Leave offline mode unset when the model still needs to be downloaded.

Run frontend checks:

```bash
node --check static/app.js
node tests/test_frontend.cjs
```

The JavaScript checks target the Flask frontend. Model integration tests use synthetic images to verify execution and output behavior; they do not measure classification accuracy. The Streamlit pages and live prediction flow were manually checked by the maintainer.

### Continuous Integration

[GitHub Actions](https://github.com/genocide-dj/Plant-Disease-Detector/actions) installs dependencies and runs API, real-model integration, and frontend checks on Linux for pushes and pull requests. A successful Linux CI run was verified during development.

## Deployment

### Streamlit Community Cloud

The live demo is hosted on [Streamlit Community Cloud](https://share.streamlit.io/).

Deployment settings:

| Setting | Value |
| --- | --- |
| Repository | `genocide-dj/Plant-Disease-Detector` |
| Branch | `main` |
| Main file | `streamlit_app.py` |
| Python version | `3.11` |

`requirements.txt` declares the Python dependencies, and `packages.txt` declares the Linux libraries needed by OpenCV. The public model does not require Kaggle or GitHub tokens in application secrets.

### Flask Hosting

The Flask application can also run on a suitably provisioned Linux host:

```bash
gunicorn -c gunicorn.conf.py app:app
```

The configuration uses one worker process and two threads. Predictions are serialized, and overlapping Flask prediction requests receive HTTP 429. `/healthz` checks the HTTP process; `/readyz` checks model initialization.

An earlier deployment on Render's 512 MB instance exceeded the memory limit. Successful deployment requires checking actual model-loading and inference memory usage; a successful package build alone is insufficient. A Docker setup for the Streamlit interface is included; see Run with Docker above.

## Security and Limitations

- JPEG/PNG uploads are limited to 10 MB and 16 megapixels in the standard implementation. The application does not intentionally persist uploaded photos to disk.
- Failed Flask requests return JSON errors without exposing internal exception details. Exceptions are logged server-side; structured JSON logging is not yet implemented.
- Previously exposed Kaggle and GitHub credentials were reported revoked by the maintainer. Kaggle credential files were removed from the current Git tree. Historical commits may still contain obsolete values; history cleanup has not been claimed as complete.
- Never commit credentials, `.env` files, dataset archives, or private images. Use the hosting platform's secrets configuration if an integration later requires credentials.
- Disease information comes from `diseases.py`; the application does **not** use Anthropic-generated recommendations.
- Grad-CAM highlights model attention, not confirmed disease boundaries. Heatmaps can be unavailable for uncertain results or generation failures.
- Treatment guidance, government-scheme amounts, eligibility rules, and helplines require verification against current authoritative sources.
- Independent field-photo evaluation, confidence calibration, and load testing remain future work.

## License

No license has been added to this repository. Do not assume the project is MIT-licensed; review applicable code, model, and dataset terms before reuse.
