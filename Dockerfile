# Используем официальный образ Python
FROM python:3.11-slim

# Устанавливаем рабочую директорию
WORKDIR /app

# Копируем файл зависимостей
COPY requirements.txt .

# Устанавливаем зависимости
RUN pip install --no-cache-dir -r requirements.txt

# Копируем исходный код
COPY . .

# Создаем директории для загрузок и данных
RUN mkdir -p uploads
RUN mkdir -p data

# Открываем порты
EXPOSE 8000
EXPOSE 8501

# Команда по умолчанию для запуска API сервиса
CMD ["python", "service/main.py"]
