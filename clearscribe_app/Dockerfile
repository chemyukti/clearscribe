# ClearScribe container (Hugging Face Spaces, Docker SDK). Build from the repository root:
#   docker build -f clearscribe_app/Dockerfile -t clearscribe-app .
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

# Download every model and the detector's unigram table while building; the running app then
# needs no network (except for the optional LLM correction).
COPY --chown=user clearscribe clearscribe
COPY --chown=user clearscribe_app/__init__.py clearscribe_app/config.py clearscribe_app/download_models.py \
     clearscribe_app/risk.py clearscribe_app/noise.py clearscribe_app/
COPY --chown=user clearscribe_app/g9noise clearscribe_app/g9noise
RUN python -m clearscribe_app.download_models
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY --chown=user clearscribe_app clearscribe_app

EXPOSE 7860
# One worker: the models and the live recording sessions live in memory.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", \
     "--timeout", "600", "clearscribe_app.app:create_app()"]
