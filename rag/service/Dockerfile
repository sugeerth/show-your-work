FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
# Runs keyless by default; pass API keys via -e or --env-file to enable providers.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
