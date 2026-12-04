FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir -e .

COPY data/ data/
COPY frontend/dist/ frontend/dist/

ENV ATSP_API_HOST=0.0.0.0
ENV ATSP_API_PORT=8080
ENV ATSP_CORS_ORIGINS=*

EXPOSE 8080

CMD ["python", "-m", "atsp.api"]
