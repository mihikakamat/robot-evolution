FROM continuumio/miniconda3

# Set working directory
WORKDIR /workspace

# Install build tools for compiling C extensions
RUN apt-get update && \
    apt-get install -y gcc g++ make && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Create conda environment with Python 3.11 and install ffmpeg
RUN conda create -n asi python=3.11 -y && \
    conda install -n asi -c conda-forge ffmpeg -y && \
    conda clean -afy

# Install Python dependencies
RUN /opt/conda/envs/asi/bin/pip install --no-cache-dir \
    attrs \
    mujoco==3.3.7 \
    jinja2 \
    lxml \
    numpy \
    tqdm \
    tyro \
    einops \
    networkx \
    scipy \
    rich \
    matplotlib \
    pandas \
    seaborn \
    tensorboard \
    torch \
    rsl-rl-lib \
    warp

# Install cffi for C extensions
RUN /opt/conda/envs/asi/bin/pip install --no-cache-dir cffi

# Activate conda environment by default
ENV PATH="/opt/conda/envs/asi/bin:$PATH"
ENV CONDA_DEFAULT_ENV=asi

# Set the shell to use the conda environment
SHELL ["conda", "run", "-n", "asi", "/bin/bash", "-c"]

CMD ["/bin/bash"]
