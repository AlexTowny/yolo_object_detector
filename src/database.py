import sqlite3
from datetime import datetime
from typing import List, Dict, Any
import json
import os

class PredictionDatabase:
    def __init__(self, db_path: str = "predictions.db"):
        """
        Инициализация базы данных для хранения истории предсказаний
        """
        self.db_path = db_path
        # Создаем директорию для базы данных, если она не существует
        db_dir = os.path.dirname(db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)
        self.init_database()
    
    def init_database(self):
        """
        Инициализация таблицы в базе данных
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_file TEXT,
                timestamp TEXT,
                model_version TEXT,
                result TEXT,
                confidence REAL,
                latency REAL,
                errors TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def save_prediction(self, prediction_data: Dict[str, Any]):
        """
        Сохранение результата предсказания в базу данных
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO predictions 
            (input_file, timestamp, model_version, result, confidence, latency, errors)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            prediction_data.get('input_file', ''),
            prediction_data.get('timestamp', datetime.now().isoformat()),
            prediction_data.get('model_version', ''),
            json.dumps(prediction_data.get('result', {})),
            prediction_data.get('confidence', 0.0),
            prediction_data.get('latency', 0.0),
            prediction_data.get('errors', '')
        ))
        
        conn.commit()
        conn.close()
    
    def get_predictions(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Получение последних предсказаний из базы данных
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, input_file, timestamp, model_version, result, confidence, latency, errors
            FROM predictions
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        predictions = []
        for row in rows:
            predictions.append({
                'id': row[0],
                'input_file': row[1],
                'timestamp': row[2],
                'model_version': row[3],
                'result': json.loads(row[4]) if row[4] else {},
                'confidence': row[5],
                'latency': row[6],
                'errors': row[7]
            })
        
        return predictions
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Получение статистики по предсказаниям
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT 
                COUNT(*) as total_predictions,
                AVG(confidence) as avg_confidence,
                AVG(latency) as avg_latency
            FROM predictions
        ''')
        
        row = cursor.fetchone()
        conn.close()
        
        return {
            'total_predictions': row[0] if row[0] else 0,
            'avg_confidence': row[1] if row[1] else 0.0,
            'avg_latency': row[2] if row[2] else 0.0
        }