# DeepEval has many dependencies, so it stays out of the API image.
FROM python:3.13-slim
WORKDIR /srv
RUN pip install --no-cache-dir deepeval==4.3.7
RUN pip install --no-cache-dir httpx==0.29.0
ENV DEEPEVAL_TELEMETRY_OPT_OUT=YES
ENTRYPOINT ["python", "eval/judge.py"]
