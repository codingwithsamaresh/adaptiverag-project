FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends git npm ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
ENV PYTHONPATH=/install/lib/python3.12/site-packages
COPY . .
RUN python scripts/fetch_assets.py && python scripts/build_index.py

FROM python:3.12-slim
WORKDIR /app
COPY --from=build /install /usr/local
COPY --from=build /app/adaptiverag adaptiverag
COPY --from=build /app/models models
COPY --from=build /app/artifacts/index artifacts/index
COPY --from=build /app/artifacts/policies artifacts/policies
RUN useradd -u 1000 -m app && mkdir var && chown app var
USER app
ENV FEEDBACK_DB=/app/var/feedback.sqlite PORT=7860 PYTHONUNBUFFERED=1
EXPOSE 7860
HEALTHCHECK --interval=30s --start-period=30s CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
CMD ["python", "-m", "adaptiverag.server"]
