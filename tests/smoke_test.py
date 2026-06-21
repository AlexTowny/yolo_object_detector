#!/usr/bin/env python3
"""
Smoke test для проверки базовой функциональности сервиса детекции объектов.
Проверяет, что сервис стартует и возвращает корректные ответы.
"""

import requests
import time
import sys
import os

def test_service_availability(base_url="http://localhost:8000", timeout=30):
    """
    Проверяет, что сервис доступен и отвечает на запросы.
    """
    print("🔍 Проверка доступности сервиса...")
    
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = requests.get(f"{base_url}/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Сервис доступен. Версия модели: {data.get('model_version', 'неизвестна')}")
                return True
        except requests.exceptions.RequestException:
            pass
        
        print("⏳ Сервис еще не доступен, ждем...")
        time.sleep(2)
    
    print("❌ Сервис не стал доступен в течение таймаута")
    return False

def test_basic_endpoints(base_url="http://localhost:8000"):
    """
    Проверяет базовые эндпоинты сервиса.
    """
    print("\n🔍 Проверка базовых эндпоинтов...")
    
    # Тест /health
    try:
        response = requests.get(f"{base_url}/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        print("✅ Эндпоинт /health работает корректно")
    except Exception as e:
        print(f"❌ Ошибка при тестировании /health: {e}")
        return False
    
    # Тест /stats
    try:
        response = requests.get(f"{base_url}/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_predictions" in data
        assert "avg_confidence" in data
        assert "avg_latency" in data
        print("✅ Эндпоинт /stats работает корректно")
    except Exception as e:
        print(f"❌ Ошибка при тестировании /stats: {e}")
        return False
    
    # Тест /predictions (история)
    try:
        response = requests.get(f"{base_url}/predictions?limit=5")
        # Даже если история пуста, эндпоинт должен возвращать 200
        assert response.status_code == 200
        print("✅ Эндпоинт /predictions работает корректно")
    except Exception as e:
        print(f"❌ Ошибка при тестировании /predictions: {e}")
        return False
    
    return True

def main():
    """
    Основная функция smoke-test.
    """
    print("🚀 Запуск smoke-test для Object Detection API")
    print("=" * 50)
    
    base_url = "http://localhost:8000"
    
    # Проверяем доступность сервиса
    if not test_service_availability(base_url):
        print("\n❌ Smoke-test провален: сервис недоступен")
        return 1
    
    # Проверяем базовые эндпоинты
    if not test_basic_endpoints(base_url):
        print("\n❌ Smoke-test провален: ошибки в работе эндпоинтов")
        return 1
    
    print("\n🎉 Smoke-test пройден успешно!")
    print("✅ Сервис полностью функционален и готов к использованию")
    return 0

if __name__ == "__main__":
    sys.exit(main())