# Dockerfile
FROM python:3.9-slim

WORKDIR /app

# Upgrade pip (suppress version check warning if needed)
RUN pip install --upgrade pip \
    && pip install --no-cache-dir --upgrade setuptools wheel

# Устанавливаем системные зависимости
RUN apt-get update && apt-get install -y \
    curl \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Копируем requirements.txt
COPY requirements.txt .

# Устанавливаем Python зависимости
RUN pip install --no-cache-dir  -r requirements.txt

# Создаем папку для данных
RUN mkdir -p /app/data

# Копируем код приложения
COPY faiss_service.py .

# Добавляем healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["python", "faiss_service.py"]