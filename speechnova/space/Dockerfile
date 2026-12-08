# ClearScribe on Hugging Face Spaces (Docker SDK).
# Upload this file as "Dockerfile" at the root of the Space, together with README.md from this folder.
# It builds a pinned commit of https://github.com/chemyukti/clearscribe (speechnova/).
FROM python:3.11-slim

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

ARG SPEECHNOVA_COMMIT=9518b8da31cc3f5d968dab2a9a07fc5d9e40c24b
RUN python -c "import io, tarfile, urllib.request; \
url = 'https://codeload.github.com/chemyukti/clearscribe/tar.gz/${SPEECHNOVA_COMMIT}'; \
tar = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read()), mode='r:gz'); \
members = [m for m in tar.getmembers() if '/' in m.name]; \
[setattr(m, 'name', m.name.split('/', 1)[1]) for m in members]; \
tar.extractall('.', members=members)" && ls

# CPU-only PyTorch keeps the image small (the default wheel bundles CUDA).
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --user -r requirements.txt

# Download every model while building; the running app then needs no network.
RUN python -m speechnova.download_models
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

EXPOSE 7860
# One worker: models and the tutor's audio clips live in memory.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", \
     "--timeout", "600", "speechnova.app:create_app()"]
