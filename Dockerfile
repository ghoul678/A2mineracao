FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM base AS treino
COPY jogos.csv.gz treinar.py ./
RUN python treinar.py

FROM base AS web
COPY --from=treino /app/artefatos ./artefatos
COPY app.py .
COPY templates ./templates
USER 10001:10001
ENV PORT=10000
EXPOSE 10000
CMD ["sh","-c","exec gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 2 --access-logfile - app:app"]
