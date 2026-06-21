# Object Detection Service

Сервис детекции объектов на изображениях на базе предобученной модели **YOLO11n** (`models/yolo11n_t.pt`).

Классы: `pedestrian`, `people`, `car`, `bus`.

## Возможности

- REST API на FastAPI: `/health`, `/predict`, `/batch_predict`, `/stats`, `/history`
- Веб-интерфейс на Streamlit с drag-and-drop загрузкой изображений
- Отображение bounding boxes вокруг найденных объектов
- Сохранение истории запусков в SQLite
- Docker и docker-compose для воспроизводимого запуска
- Smoke-тесты

## Быстрый старт (локально)

```bash
cd practice_ai
pip install -r requirements.txt
python -m service.main
```

Откройте в браузере: [http://localhost:8008](http://localhost:8008)

Для запуска веб-интерфейса в отдельном терминале:
```bash
streamlit run service/streamlit_app.py
```

Веб-интерфейс будет доступен по адресу: [http://localhost:8501](http://localhost:8501)

## Запуск через Docker

```bash
cd practice_ai
docker compose up --build
```

API будет доступен по адресу: [http://localhost:8008](http://localhost:8008)
Веб-интерфейс будет доступен по адресу: [http://localhost:8501](http://localhost:8501)

## API

### `GET /health`
Проверка готовности сервиса и загруженной модели.

### `POST /predict`
Принимает изображение (`multipart/form-data`, поле `file`).

Параметры:
- `confidence` — порог уверенности (по умолчанию `0.25`)

### `POST /batch_predict`
Пакетная обработка до 10 изображений.

Параметры:
- `confidence` — порог уверенности (по умолчанию `0.25`)

### `GET /stats`
Сводная статистика: число запусков, средняя уверенность, средняя задержка.

### `GET /predictions`
История последних запусков (по умолчанию 100 записей, можно указать параметр `limit`).

## Структура проекта

```
yolo_object_detector/
├── configs/
│   └── service_config.yaml
├── models/
│   ├── yolo11n_t.pt
│   ├── model_config.json
│   └── classes.json
├── service/
│   ├── main.py
│   └── streamlit_app.py
├── src/
│   ├── model.py
│   └── database.py
├── tests/
│   └── smoke_test.py
├── data/
├── uploads/
├── outputs/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── test_model_loading.py
```

## Тесты

```bash
cd practice_ai
python tests/smoke_test.py
```

## Примечания

- Модель должна находиться в `models/yolo11n_t.pt`
- Результаты и история сохраняются в `data/predictions.db`
- Загруженные изображения сохраняются в `uploads/`
