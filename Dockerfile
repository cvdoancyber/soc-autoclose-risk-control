# Môi trường tái lập cho các thực nghiệm.
#
#   docker build -t soc-autoclose-risk-control .
#   docker run --rm -v "$PWD/results:/work/results" soc-autoclose-risk-control            # E1-E7, profile quick
#   docker run --rm -v "$PWD/results:/work/results" soc-autoclose-risk-control \
#       python -m autoclose.experiments.run --exp e3 --profile full --jobs 8
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

RUN apt-get update \
    && apt-get install -y --no-install-recommends make libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[lightgbm,parquet]"

COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests
COPY Makefile ./

CMD ["make", "quick"]
