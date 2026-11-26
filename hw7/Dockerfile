FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385
RUN pip install --no-cache-dir transformers==4.55.2 datasets==4.1.1 accelerate==1.10.1 llmcompressor==0.8.1 compressed-tensors==0.12.2 numpy==2.2.6 pandas==2.2.3 'safetensors>=0.5' 'huggingface-hub<1' tqdm ipython nbformat nbclient ipykernel
ENV HF_HOME=/cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
WORKDIR /homework/hw7
CMD ["sleep", "infinity"]
