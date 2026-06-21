import uvicorn
import time
import yaml
import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import sys
import json

# Добавляем путь к src для импорта модулей
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from model import ObjectDetector
from database import PredictionDatabase

# Загрузка конфигурации
config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'service_config.yaml')
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

# Инициализация приложения FastAPI
app = FastAPI(
    title="Object Detection API",
    description="API для детекции объектов на изображениях с использованием YOLO11n. Поддерживает 4 класса: pedestrian, people, car, bus.",
    version="1.0.0"
)

# Инициализация модели и базы данных
model = ObjectDetector(
    model_config_path=config['model']['config_path'],
    classes_path=config['model']['classes_path'],
    weights_path=config['model']['path']
)

db = PredictionDatabase(db_path=config['database']['url'].replace('sqlite:///', ''))

class DetectionResult(BaseModel):
    class_name: str
    confidence: float
    bbox: Dict[str, int]

class DetectionResponse(BaseModel):
    detections: List[Dict[str, Any]]
    total_objects: int
    model_version: str

class BatchDetectionResponse(BaseModel):
    results: List[DetectionResponse]

class HealthResponse(BaseModel):
    status: str
    model_version: str

class StatsResponse(BaseModel):
    total_predictions: int
    avg_confidence: float
    avg_latency: float

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Проверка состояния сервиса"""
    return HealthResponse(
        status="healthy",
        model_version=model.config["version"]
    )

@app.post("/predict", response_model=DetectionResponse)
async def detect_objects(
    file: UploadFile = File(...),
    confidence: float = Query(0.25, ge=0.0, le=1.0, description="Порог уверенности для детекции")
):
    """Детекция объектов на одном изображении"""
    start_time = time.time()
    
    try:
        # Читаем содержимое файла
        contents = await file.read()
        
        # Выполняем детекцию объектов
        detection_result = model.detect_objects(contents, confidence)
        
        # Вычисляем задержку
        latency = time.time() - start_time
        
        # Сохраняем результат в базу данных
        db.save_prediction({
            'input_file': file.filename,
            'model_version': model.config["version"],
            'result': detection_result,
            'confidence': detection_result.get("total_objects", 0),
            'latency': latency,
            'errors': detection_result.get("error", "")
        })
        
        return DetectionResponse(**detection_result)
        
    except Exception as e:
        latency = time.time() - start_time
        # Сохраняем ошибку в базу данных
        db.save_prediction({
            'input_file': file.filename if file else '',
            'model_version': model.config["version"],
            'result': {},
            'confidence': 0.0,
            'latency': latency,
            'errors': str(e)
        })
        
        raise HTTPException(status_code=500, detail=f"Ошибка при обработке изображения: {str(e)}")

@app.post("/batch_predict", response_model=BatchDetectionResponse)
async def batch_detect_objects(
    files: List[UploadFile] = File(...),
    confidence: float = Query(0.25, ge=0.0, le=1.0, description="Порог уверенности для детекции")
):
    """Пакетная детекция объектов на нескольких изображениях"""
    start_time = time.time()
    
    try:
        # Читаем содержимое всех файлов
        images_data = []
        filenames = []
        for file in files:
            contents = await file.read()
            images_data.append(contents)
            filenames.append(file.filename)
        
        # Выполняем пакетную детекцию
        batch_results = model.batch_detect(images_data, confidence)
        
        # Вычисляем задержку
        latency = time.time() - start_time
        
        # Сохраняем результаты в базу данных
        for i, result in enumerate(batch_results):
            db.save_prediction({
                'input_file': filenames[i],
                'model_version': model.config["version"],
                'result': result,
                'confidence': result.get("total_objects", 0),
                'latency': latency / len(batch_results),  # Распределяем latency между изображениями
                'errors': result.get("error", "")
            })
        
        return BatchDetectionResponse(results=batch_results)
        
    except Exception as e:
        latency = time.time() - start_time
        # Сохраняем ошибку в базу данных для каждого файла
        for filename in filenames:
            db.save_prediction({
                'input_file': filename,
                'model_version': model.config["version"],
                'result': {},
                'confidence': 0.0,
                'latency': latency / len(filenames) if filenames else 0,
                'errors': str(e)
            })
        
        raise HTTPException(status_code=500, detail=f"Ошибка при пакетной обработке изображений: {str(e)}")

@app.get("/predictions")
async def get_predictions(limit: int = 100):
    """Получение истории предсказаний"""
    predictions = db.get_predictions(limit)
    return predictions

@app.get("/metrics", response_model=StatsResponse)
@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Получение статистики по предсказаниям"""
    stats = db.get_stats()
    return StatsResponse(**stats)

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=config['api']['host'],
        port=config['api']['port'],
        reload=config['api']['reload']
    )
