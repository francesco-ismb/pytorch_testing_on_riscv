FROM riscv64/ubuntu:24.04

USER ubuntu
WORKDIR /home/ubuntu

ENV PATH="/home/ubuntu/.local/bin:${PATH}"

USER root
RUN apt-get update && apt-get install -y \
    python3.12 python3.12-venv python3.12-dev \
    build-essential curl \
    libjpeg-dev zlib1g-dev libpng-dev libfreetype6-dev liblcms2-dev \
    libopenjp2-7-dev libtiff-dev tk-dev tcl-dev libwebp-dev libharfbuzz-dev \
    libfribidi-dev libxcb1-dev \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

USER ubuntu

RUN python3.12 -m venv ~/venv
ENV PATH="/home/ubuntu/venv/bin:${PATH}"

RUN python -m ensurepip --upgrade && pip install --upgrade pip setuptools wheel

RUN pip install https://github.com/vitamin-v-software/datanalytics_riscv/releases/download/torch-rv64gc-0.1/torch-2.10.0a0+gitae25ec5-cp312-cp312-linux_riscv64.whl
RUN pip install https://github.com/vitamin-v-software/datanalytics-rsicv/releases/download/torch-rv64gc-0.1/torchvision-0.25.0a0+f5c6c2e-cp312-cp312-linux_riscv64.whl

USER root

RUN apt-get update && apt-get install -y libssl-dev gfortran cmake libopenblas-dev
RUN pip install scipy

USER ubuntu
RUN python --version && pip list
