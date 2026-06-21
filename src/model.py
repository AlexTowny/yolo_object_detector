import json
import numpy as np
from typing import List, Dict, Any
import os
import cv2
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, model_config_path: str, classes_path: str, weights_path: str):
        """
        Инициализация детектора объектов YOLO11n
        """
        # Загружаем конфигурацию модели
        with open(model_config_path, 'r') as f:
            self.config = json.load(f)
        
        # Загружаем классы
        with open(classes_path, 'r') as f:
            self.classes = json.load(f)
        
        # Загружаем предобученную модель YOLO11n
        try:
            self.model = YOLO(weights_path)
            self.model_loaded = True
        except Exception as e:
            print(f"Не удалось загрузить модель: {e}")
            self.model_loaded = False
        
        self.num_classes = len(self.classes)
    
    def detect_objects(self, image_data: bytes, confidence_threshold: float = 0.25) -> Dict[str, Any]:
        """
        Детекция объектов на изображении
        """
        if not self.model_loaded:
            return {
                "error": "Модель не загружена",
                "detections": [],
                "total_objects": 0
            }
        
        try:
            # Преобразуем байты в изображение
            nparr = np.frombuffer(image_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Выполняем детекцию
            results = self.model(img, conf=confidence_threshold)
            
            # Обрабатываем результаты
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Получаем координаты bounding box
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Проверяем, что class_id в допустимом диапазоне
                        if class_id < len(self.classes):
                            class_name = self.classes[class_id]
                        else:
                            class_name = f"unknown_{class_id}"
                        
                        detections.append({
                            "class": class_name,
                            "confidence": confidence,
                            "bbox": {
                                "x1": int(x1),
                                "y1": int(y1),
                                "x2": int(x2),
                                "y2": int(y2)
                            }
                        })
            
            return {
                "detections": detections,
                "total_objects": len(detections),
                "model_version": self.config["version"]
            }
            
        except Exception as e:
            return {
                "error": f"Ошибка при обработке изображения: {str(e)}",
                "detections": [],
                "total_objects": 0
            }
    
    def batch_detect(self, images_data: List[bytes], confidence_threshold: float = 0.25) -> List[Dict[str, Any]]:
        """
        Пакетная детекция объектов на нескольких изображениях
        """
        results = []
        for image_data in images_data:
            results.append(self.detect_objects(image_data, confidence_threshold))
        return results