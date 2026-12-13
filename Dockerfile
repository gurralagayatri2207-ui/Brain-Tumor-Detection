FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=-1 MODEL_DIR=/srv/model DATA_DIR=/srv/state
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -m worker && mkdir state && chown worker state
COPY requirements.txt .
RUN --mount=type=secret,id=ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi && pip install --no-cache-dir -r requirements.txt
COPY . .
ENV TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1 TF_ENABLE_ONEDNN_OPTS=0
USER worker
EXPOSE 8080
CMD ["waitress-serve", "--listen=0.0.0.0:8080", "--max-request-body-size=10485760", "app.app:app"]
