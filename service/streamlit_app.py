import streamlit as st
import requests
import pandas as pd
import json
import os
from PIL import Image, ImageDraw
import io
import numpy as np

# Конфигурация страницы
st.set_page_config(
    page_title="Детекция объектов",
    page_icon="🔍",
    layout="wide"
)

# Заголовок приложения
st.title("🔍 Сервис детекции объектов")
st.markdown("---")

# Боковая панель
st.sidebar.header("Настройки")
api_url = st.sidebar.text_input(
    "URL API", 
    "http://api:8000",
    help="Адрес сервера API"
)

confidence_threshold = st.sidebar.slider(
    "Порог уверенности", 
    min_value=0.0, 
    max_value=1.0, 
    value=0.25, 
    step=0.05,
    help="Минимальный уровень уверенности для отображения детекций"
)

# Проверка состояния сервиса
try:
    health_response = requests.get(f"{api_url}/health")
    if health_response.status_code == 200:
        health_data = health_response.json()
        st.sidebar.success(f"Сервис доступен (v{health_data['model_version']})")
    else:
        st.sidebar.error("Сервис недоступен")
except requests.exceptions.RequestException:
    st.sidebar.warning("Не удалось подключиться к сервису")

# Функция для рисования bounding boxes на изображении
def draw_bounding_boxes(image_bytes, detections):
    # Преобразуем байты в изображение PIL
    image = Image.open(io.BytesIO(image_bytes))
    draw = ImageDraw.Draw(image)
    
    # Цвета для разных классов
    colors = {
        "pedestrian": "red",
        "people": "blue",
        "car": "green",
        "bus": "orange"
    }
    
    # Рисуем bounding boxes
    for detection in detections:
        bbox = detection["bbox"]
        class_name = detection["class"]
        confidence = detection["confidence"]
        
        # Координаты bounding box
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
        
        # Выбираем цвет для класса
        color = colors.get(class_name, "yellow")
        
        # Рисуем прямоугольник
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        
        # Добавляем текст с классом и уверенностью
        label = f"{class_name}: {confidence:.2f}"
        draw.text((x1, y1 - 10), label, fill=color)
    
    return image

# Вкладки
tab1, tab2, tab3 = st.tabs(["📷 Детекция", "📊 Статистика", "📚 История"])

with tab1:
    st.header("Детекция объектов на изображениях")
    
    # Загрузка изображений
    uploaded_files = st.file_uploader(
        "Выберите изображения", 
        type=["jpg", "jpeg", "png"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        # Отображение загруженных изображений
        cols = st.columns(min(len(uploaded_files), 3))
        for i, uploaded_file in enumerate(uploaded_files):
            with cols[i % 3]:
                image = Image.open(uploaded_file)
                st.image(image, caption=uploaded_file.name, use_column_width=True)
        
        # Кнопка для выполнения детекции
        if st.button("🔍 Выполнить детекцию", type="primary"):
            with st.spinner("Обработка изображений..."):
                try:
                    if len(uploaded_files) == 1:
                        # Одиночная детекция
                        uploaded_file = uploaded_files[0]
                        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                        params = {"confidence": confidence_threshold}
                        response = requests.post(f"{api_url}/predict", files=files, params=params)
                        
                        if response.status_code == 200:
                            result = response.json()
                            
                            # Отображение результата
                            st.subheader(f"Результат для {uploaded_file.name}")
                            st.metric("Общее количество объектов", result['total_objects'])
                            
                            if result['detections']:
                                # Отображение изображения с bounding boxes
                                processed_image = draw_bounding_boxes(uploaded_file.getvalue(), result['detections'])
                                st.image(processed_image, caption="Детекция объектов", use_column_width=True)
                                
                                # Таблица с детекциями
                                st.subheader("Найденные объекты")
                                detections_data = []
                                for detection in result['detections']:
                                    detections_data.append({
                                        'Класс': detection['class'],
                                        'Уверенность': f"{detection['confidence']:.4f}",
                                        'Координаты': f"({detection['bbox']['x1']}, {detection['bbox']['y1']}) - ({detection['bbox']['x2']}, {detection['bbox']['y2']})"
                                    })
                                
                                detections_df = pd.DataFrame(detections_data)
                                st.table(detections_df)
                            else:
                                st.info("Объекты не найдены")
                        else:
                            st.error(f"Ошибка API: {response.text}")
                    
                    else:
                        # Пакетная детекция
                        files = [("files", (uf.name, uf.getvalue(), uf.type)) for uf in uploaded_files]
                        params = {"confidence": confidence_threshold}
                        response = requests.post(f"{api_url}/batch_predict", files=files, params=params)
                        
                        if response.status_code == 200:
                            result = response.json()
                            
                            # Отображение результатов для каждого изображения
                            st.subheader("Результаты детекции")
                            for i, detection_result in enumerate(result['results']):
                                uploaded_file = uploaded_files[i]
                                st.markdown(f"### {uploaded_file.name}")
                                st.metric("Общее количество объектов", detection_result['total_objects'])
                                
                                if detection_result['detections']:
                                    # Отображение изображения с bounding boxes
                                    processed_image = draw_bounding_boxes(uploaded_file.getvalue(), detection_result['detections'])
                                    st.image(processed_image, caption="Детекция объектов", use_column_width=True)
                                    
                                    # Таблица с детекциями
                                    detections_data = []
                                    for detection in detection_result['detections']:
                                        detections_data.append({
                                            'Класс': detection['class'],
                                            'Уверенность': f"{detection['confidence']:.4f}",
                                            'Координаты': f"({detection['bbox']['x1']}, {detection['bbox']['y1']}) - ({detection['bbox']['x2']}, {detection['bbox']['y2']})"
                                        })
                                    
                                    detections_df = pd.DataFrame(detections_data)
                                    st.table(detections_df)
                                else:
                                    st.info("Объекты не найдены")
                                st.markdown("---")
                        else:
                            st.error(f"Ошибка API: {response.text}")
                
                except Exception as e:
                    st.error(f"Ошибка при обработке изображений: {str(e)}")

with tab2:
    st.header("Статистика сервиса")
    
    try:
        stats_response = requests.get(f"{api_url}/stats")
        if stats_response.status_code == 200:
            stats = stats_response.json()
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Всего предсказаний", stats['total_predictions'])
            col2.metric("Средняя уверенность", f"{stats['avg_confidence']:.4f}")
            col3.metric("Среднее время обработки", f"{stats['avg_latency']:.4f} сек")
            
            # Дополнительная информация
            st.info("Статистика обновляется автоматически при каждом новом предсказании.")
        else:
            st.error("Не удалось получить статистику")
    except requests.exceptions.RequestException:
        st.warning("Не удалось подключиться к сервису для получения статистики")

with tab3:
    st.header("История предсказаний")
    
    try:
        # Получение истории предсказаний
        predictions_response = requests.get(f"{api_url}/predictions?limit=50")
        if predictions_response.status_code == 200:
            predictions = predictions_response.json()
            
            if predictions:
                # Отображение истории в виде таблицы
                st.subheader("Последние предсказания")
                
                # Подготовка данных для отображения
                history_data = []
                for pred in predictions:
                    # Получаем количество объектов из результата
                    result = pred['result']
                    total_objects = result.get('total_objects', 0) if isinstance(result, dict) else 0
                    
                    history_data.append({
                        'Время': pred['timestamp'].split('.')[0],  # Убираем миллисекунды
                        'Файл': pred['input_file'] or 'Неизвестно',
                        'Объектов': total_objects,
                        'Уверенность': f"{pred['confidence']:.4f}" if pred['confidence'] else 'N/A',
                        'Версия модели': pred['model_version'],
                        'Ошибки': pred['errors'] if pred['errors'] else 'Нет'
                    })
                
                # Создание DataFrame и отображение
                history_df = pd.DataFrame(history_data)
                st.dataframe(history_df, use_container_width=True)
                
                # Дополнительная информация
                st.info(f"Всего записей в истории: {len(predictions)}")
            else:
                st.info("История предсказаний пуста. Выполните детекцию изображений для заполнения истории.")
        else:
            st.error("Не удалось получить историю предсказаний")
    except requests.exceptions.RequestException:
        st.warning("Не удалось подключиться к сервису для получения истории предсказаний")
    except Exception as e:
        st.error(f"Ошибка при получении истории предсказаний: {str(e)}")

# Информация о проекте
st.markdown("---")
st.caption("Этот сервис использует модель YOLO11n для детекции объектов на изображениях. "
          "Загруженные изображения обрабатываются сервером и результаты сохраняются в базе данных.")
