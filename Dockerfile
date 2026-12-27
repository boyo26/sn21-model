# SN21 miner model: LightGBM quantile models + small neural nets (numpy) over engineered episode features.
# Runs with --network=none, read-only root, 3 GB address-space cap, 15 CPU-min per basket.
FROM python:3.12-slim
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 \
    PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir numpy==2.5.5 lightgbm==4.7.0
COPY predict.py nnp.py season.py month.py features.py features_x.py features_f.py /app/
COPY artifacts/ /app/artifacts/
COPY artifacts_f/ /app/artifacts_f/
ENTRYPOINT ["python3", "-u", "/app/predict.py"]
