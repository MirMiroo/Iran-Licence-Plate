import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional


class PlateDatabase:
    """Database handler for storing detected license plates."""

    def __init__(self, db_path: str = "database/plates.db"):
        """Initialize database connection."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = None
        self._lock = threading.Lock()
        self.init_database()

    def init_database(self):
        """Create database table if it doesn't exist."""
        self.connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        cursor = self.connection.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detected_plates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT NOT NULL,
                detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                full_image_path TEXT,
                cropped_image_path TEXT,
                confidence REAL,
                is_duplicate BOOLEAN DEFAULT 0,
                duplicate_of_id INTEGER,
                FOREIGN KEY(duplicate_of_id) REFERENCES detected_plates(id)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_id INTEGER NOT NULL,
                detection_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(plate_id) REFERENCES detected_plates(id)
            )
        ''')

        self.connection.commit()

    def insert_plate(self, plate_number: str, full_image_path: str = None,
                    cropped_image_path: str = None, confidence: float = 0.0,
                    is_duplicate: bool = False, duplicate_of_id: int = None) -> int:
        """Insert a detected plate into database."""
        with self._lock:
            cursor = self.connection.cursor()
            cursor.execute('''
                INSERT INTO detected_plates
                (plate_number, full_image_path, cropped_image_path, confidence, is_duplicate, duplicate_of_id)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (plate_number, full_image_path, cropped_image_path, confidence, is_duplicate, duplicate_of_id))
            self.connection.commit()
            return cursor.lastrowid

    def get_recent_plate(self, plate_number: str, time_window_seconds: int = 300) -> Optional[Tuple]:
        """Check if plate was detected recently (cooldown system)."""
        with self._lock:
            cursor = self.connection.cursor()
            cursor.execute('''
                SELECT id, detected_at FROM detected_plates
                WHERE plate_number = ?
                ORDER BY detected_at DESC LIMIT 1
            ''', (plate_number,))
            result = cursor.fetchone()
        if result:
            detected_time = datetime.fromisoformat(result[1])
            time_diff = (datetime.now() - detected_time).total_seconds()
            if time_diff < time_window_seconds:
                return result
        return None

    def get_all_plates(self) -> List[Tuple]:
        """Get all detected plates from database."""
        with self._lock:
            cursor = self.connection.cursor()
            cursor.execute('SELECT * FROM detected_plates ORDER BY detected_at DESC')
            return cursor.fetchall()

    def get_plates_by_date(self, start_date: str, end_date: str) -> List[Tuple]:
        """Get plates detected within a date range."""
        with self._lock:
            cursor = self.connection.cursor()
            cursor.execute('''
                SELECT * FROM detected_plates
                WHERE DATE(detected_at) BETWEEN ? AND ?
                ORDER BY detected_at DESC
            ''', (start_date, end_date))
            return cursor.fetchall()

    def search_plate(self, plate_number: str) -> List[Tuple]:
        """Search for a specific plate number."""
        with self._lock:
            cursor = self.connection.cursor()
            cursor.execute('''
                SELECT * FROM detected_plates
                WHERE plate_number LIKE ?
                ORDER BY detected_at DESC
            ''', (f"%{plate_number}%",))
            return cursor.fetchall()

    def delete_plate(self, plate_id: int):
        """Delete a plate record."""
        with self._lock:
            cursor = self.connection.cursor()
            cursor.execute('DELETE FROM detected_plates WHERE id = ?', (plate_id,))
            self.connection.commit()

    def close(self):
        """Close database connection."""
        with self._lock:
            if self.connection:
                self.connection.close()
                self.connection = None

    def __del__(self):
        """Destructor to close database connection."""
        self.close()
