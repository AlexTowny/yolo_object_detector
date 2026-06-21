import sys
import os

# Добавляем путь к src для импорта модулей
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from model import ObjectDetector
import yaml

# Загрузка конфигурации
config_path = os.path.join(os.path.dirname(__file__), 'configs', 'service_config.yaml')
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

print("Попытка загрузки модели...")
print(f"Путь к весам: {config['model']['path']}")

# Инициализация модели
model = ObjectDetector(
    model_config_path=config['model']['config_path'],
    classes_path=config['model']['classes_path'],
    weights_path=config['model']['path']
)

print(f"Модель загружена: {model.model_loaded}")
if model.model_loaded:
    print("✅ Модель успешно загружена!")
else:
    print("❌ Не удалось загрузить модель")
    
print(f"Количество классов: {model.num_classes}")
print(f"Классы: {model.classes}")