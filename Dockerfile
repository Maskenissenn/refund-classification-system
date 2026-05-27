FROM ubuntu:latest
LABEL authors="daniyarbissekenov"

ENTRYPOINT ["top", "-b"]

FROM python:3.10-slim

WORKDIR /app

# системные зависимости (важно для torch + PIL)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# копируем requirements
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# копируем весь проект
COPY . .

# порт FastAPI
EXPOSE 8000

# запуск
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]