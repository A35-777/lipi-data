FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/A35-777/lipi-data"
LABEL org.opencontainers.image.description="Lipi Data Gen 4.5: offline, zero-LLM multilingual document intelligence, verified table math & extractive QA for 22 Indian languages + English."
LABEL org.opencontainers.image.licenses="Apache-2.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml LICENSE READER_LICENSE.md THIRD_PARTY_NOTICES.md README.md RELEASE_NOTES.md MANIFEST.in ./
COPY src ./src

# Install CPU-only PyTorch first to keep the image compact and avoid pulling CUDA libs
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install .

ENTRYPOINT ["lipi-data"]
CMD ["--help"]
