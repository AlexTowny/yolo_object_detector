import unittest
import requests
import time
import os
from PIL import Image
import numpy as np
import io

class TestObjectDetectionAPI(unittest.TestCase):
    """Тесты для API сервиса детекции объектов"""
    
    @classmethod
    def setUpClass(cls):
        """Инициализация перед запуском всех тестов"""
        cls.base_url = "http://localhost:8000"
        cls.test_image_path = "test_image.jpg"
        
        # Создаем тестовое изображение
        img_array = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        img.save(cls.test_image_path, format='JPEG')
    
    @classmethod
    def tearDownClass(cls):
        """Очистка после запуска всех тестов"""
        # Удаляем тестовое изображение
        if os.path.exists(cls.test_image_path):
            os.remove(cls.test_image_path)
    
    def test_health_endpoint(self):
        """Тест эндпоинта /health"""
        response = requests.get(f"{self.base_url}/health")
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("status", data)
        self.assertIn("model_version", data)
        self.assertEqual(data["status"], "healthy")
    
    def test_stats_endpoint(self):
        """Тест эндпоинта /stats"""
        response = requests.get(f"{self.base_url}/stats")
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIn("total_predictions", data)
        self.assertIn("avg_confidence", data)
        self.assertIn("avg_latency", data)
        
        # Проверяем типы данных
        self.assertIsInstance(data["total_predictions"], int)
        self.assertIsInstance(data["avg_confidence"], float)
        self.assertIsInstance(data["avg_latency"], float)
    
    def test_history_endpoint(self):
        """Тест эндпоинта /predictions"""
        response = requests.get(f"{self.base_url}/predictions")
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIsInstance(data, list)
    
    def test_history_endpoint_with_limit(self):
        """Тест эндпоинта /predictions с параметром limit"""
        response = requests.get(f"{self.base_url}/predictions?limit=10")
        self.assertEqual(response.status_code, 200)
        
        data = response.json()
        self.assertIsInstance(data, list)
        self.assertLessEqual(len(data), 10)
    
    def test_predict_endpoint_structure(self):
        """Тест структуры ответа эндпоинта /predict"""
        with open(self.test_image_path, 'rb') as f:
            files = {'file': (self.test_image_path, f, 'image/jpeg')}
            params = {'confidence': 0.25}
            response = requests.post(f"{self.base_url}/predict", files=files, params=params)
        
        # Проверяем, что получили корректный ответ (даже если модель не загружена)
        self.assertIn(response.status_code, [200, 500])
        
        data = response.json()
        if response.status_code == 200:
            # Если модель загружена, проверяем структуру успешного ответа
            self.assertIn("detections", data)
            self.assertIn("total_objects", data)
            self.assertIn("model_version", data)
        elif response.status_code == 500:
            # Если модель не загружена, проверяем структуру ошибки
            self.assertIn("detail", data)

if __name__ == "__main__":
    # Проверяем, доступен ли сервис
    try:
        requests.get("http://localhost:8000/health", timeout=5)
        print("🚀 Запуск тестов API...")
        unittest.main()
    except requests.exceptions.ConnectionError:
        print("❌ API сервис недоступен. Запустите сервис перед выполнением тестов:")
        print("   python -m service.main")
        exit(1)
    except Exception as e:
        print(f"❌ Ошибка при подключении к API: {e}")
        exit(1)