FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
  build-essential \
  gcc \
  g++ \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt

RUN python -m pip install --upgrade pip setuptools wheel \
  && pip install regex \
  && pip install -r /workspace/requirements.txt

COPY thesis/code /workspace/thesis/code
COPY thesis/configs /workspace/thesis/configs
COPY thesis/README.md /workspace/thesis/README.md
COPY scripts /workspace/scripts

CMD ["bash"]