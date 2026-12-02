FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_NUM_THREADS=2

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install -r requirements.txt \
    && python -m pip check \
    && python -c "from typing_extensions import Unpack; import streamlit"

RUN useradd --create-home --uid 10001 plantdoc

COPY app.py inference.py diseases.py class_indices.json streamlit_app.py ./
COPY templates/ ./templates/
COPY static/app.js ./static/app.js
COPY tests/test_app.py ./tests/test_app.py

USER plantdoc
ENV HOME=/home/plantdoc

# Download the pinned public model during the build.
RUN python -c "from inference import MODEL_REVISION; from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='iAmantripathi/plant-disease-detector', filename='best_model.pth', revision=MODEL_REVISION, local_dir='/home/plantdoc/model')"

ENV MODEL_PATH=/home/plantdoc/model/best_model.pth \
    HF_HUB_OFFLINE=1

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).read()"

CMD ["python", "-m", "streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.maxUploadSize=10", "--browser.gatherUsageStats=false"]