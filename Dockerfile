FROM pytorch/pytorch:2.5.1-cuda11.8-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/whitebox-vlm-attack
COPY pyproject.toml constraints.txt ./
# The base image's Ninja 1.11.1.1 fails pip's platform check.
RUN python -m pip install --no-cache-dir --only-binary=:all: -c constraints.txt ninja \
    && python -m pip check
COPY src/whitebox_vlm_attack/ src/whitebox_vlm_attack/
RUN python -m pip install --no-cache-dir -c constraints.txt '.[models,test,lint]' \
    && python -m pip check \
    && python -c "import torch, torchvision, transformers, datasets; assert torch.version.cuda == '11.8'" \
    && whitebox-vlm --help >/dev/null

ENV PYTHONPATH=/workspace/whitebox-vlm-attack/src \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    HF_HOME=/workspace/whitebox-vlm-attack/results/_cache/huggingface \
    PYTEST_ADDOPTS="-o cache_dir=/tmp/pytest-cache" \
    RUFF_CACHE_DIR=/tmp/ruff-cache
CMD ["whitebox-vlm", "--help"]
