# ClearScribe container (Hugging Face Spaces, Docker SDK). Build from the repository root:
#   docker build -f speechnova/Dockerfile -t speechnova .
FROM python:3.11-slim

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small (the default wheel bundles CUDA).
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download every model while building; the running app then needs no network.
COPY --chown=user clearscribe clearscribe
COPY --chown=user speechnova/__init__.py speechnova/config.py speechnova/download_models.py speechnova/
RUN python -m speechnova.download_models
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY --chown=user speechnova speechnova

EXPOSE 7860
# One worker: models and the tutor's audio clips live in memory.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", \
     "--timeout", "600", "speechnova.app:create_app()"]
