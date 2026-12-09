# 軽い構成（静的埋め込み + LLMの並べ直し）。精度重視の full にするときは
#   docker build --build-arg EXTRAS=full -t shirube:full .
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}
ARG EXTRAS=""
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml README.md ./
COPY shirube ./shirube
COPY evals ./evals
RUN pip install --no-cache-dir -e ".${EXTRAS:+[$EXTRAS]}"
COPY data ./data
COPY models/ruri-v3-30m-static-128 ./models/ruri-v3-30m-static-128
RUN useradd --create-home app && chown -R app /app
USER app
ENV SHIRUBE_PROFILE=light
EXPOSE 8000
# SHIRUBE_API_TOKEN と ANTHROPIC_API_KEY（または AZURE_OPENAI_*）は実行時に環境変数で渡す
CMD ["uvicorn", "shirube.api:app", "--host", "0.0.0.0", "--port", "8000"]
