# cellpose-dino + packed test conda env (conda-pack)
#
# Prerequisite: bash scripts/build_trisol_image.sh packs the env -> build/test_env.tar.gz

FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/cellpose-dino \
    PATH=/opt/conda/envs/test/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Unpack the conda-packed environment inside Docker storage instead of GPFS.
COPY build/test_env.tar.gz /tmp/test_env.tar.gz
RUN mkdir -p /opt/conda/envs/test \
    && tar -xzf /tmp/test_env.tar.gz -C /opt/conda/envs/test \
    && /opt/conda/envs/test/bin/conda-unpack \
    && rm /tmp/test_env.tar.gz

WORKDIR /workspace/cellpose-dino
COPY . .

CMD ["bash", "scripts/train_ddp.sh", "configs/train_trisol.yaml"]
