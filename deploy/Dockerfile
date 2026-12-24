FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home app && mkdir -p /data /models && chown app:app /data /models

WORKDIR /app
COPY deploy/constraints.txt deploy/
# CPU build of torch first; the default PyPI build pulls in several GB of CUDA.
RUN pip install --no-cache-dir -c deploy/constraints.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

COPY pyproject.toml ./
COPY mnemosyne mnemosyne
RUN pip install --no-cache-dir -c deploy/constraints.txt ".[web]"

# Bake the models in, so a restart never depends on Hugging Face being up.
USER app
ENV HF_HOME=/models
WORKDIR /home/app
RUN python -c "\
from mnemosyne.intelligence import create_reranker; \
from mnemosyne.vectors.embedder import Embedder; \
e = Embedder(); assert len(e.embed_query('hi')) == e.dimension; \
assert create_reranker().encode_document('hi'); print('embedder backend:', e.backend)"

ENV HF_HUB_OFFLINE=1 MNEMOSYNE_DATA_DIR=/data
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"
CMD ["uvicorn", "--factory", "mnemosyne.web:create_app", "--host", "0.0.0.0", "--port", "8000"]
