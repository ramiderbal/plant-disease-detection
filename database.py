import sqlite3
import hashlib
import datetime
import os
from typing import Optional, List, Dict

class Database:
    def __init__(self, db_path="plant_disease.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize the database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP
            )
        ''')
        
        # Search history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                image_name TEXT,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                all_predictions TEXT NOT NULL,
                search_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        conn.commit()
        conn.close()
        print("✅ Database initialized successfully")
    
    def hash_password(self, password: str) -> str:
        """Hash password using SHA-256"""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def create_user(self, username: str, email: str, password: str) -> bool:
        """Create a new user"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            password_hash = self.hash_password(password)
            
            cursor.execute('''
                INSERT INTO users (username, email, password_hash)
                VALUES (?, ?, ?)
            ''', (username, email, password_hash))
            
            conn.commit()
            conn.close()
            return True
        except sqlite3.IntegrityError:
            return False  # Username or email already exists
        except Exception as e:
            print(f"Error creating user: {e}")
            return False
    
    def verify_user(self, username: str, password: str) -> Optional[Dict]:
        """Verify user credentials and return user info"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        password_hash = self.hash_password(password)
        
        cursor.execute('''
            SELECT id, username, email, created_at
            FROM users
            WHERE username = ? AND password_hash = ?
        ''', (username, password_hash))
        
        result = cursor.fetchone()
        
        if result:
            # Update last login
            cursor.execute('''
                UPDATE users SET last_login = CURRENT_TIMESTAMP
                WHERE id = ?
            ''', (result[0],))
            conn.commit()
            
            user_info = {
                'id': result[0],
                'username': result[1],
                'email': result[2],
                'created_at': result[3]
            }
            conn.close()
            return user_info
        
        conn.close()
        return None
    
    def get_user_by_id(self, user_id: int) -> Optional[Dict]:
        """Get user by ID"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, username, email, created_at, last_login
            FROM users
            WHERE id = ?
        ''', (user_id,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                'id': result[0],
                'username': result[1],
                'email': result[2],
                'created_at': result[3],
                'last_login': result[4]
            }
        return None
    
    def save_search_result(self, user_id: int, image_name: str, predicted_class: str, 
                          confidence: float, all_predictions: str) -> bool:
        """Save search result to history"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO search_history (user_id, image_name, predicted_class, confidence, all_predictions)
                VALUES (?, ?, ?, ?, ?)
            ''', (user_id, image_name, predicted_class, confidence, all_predictions))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Error saving search result: {e}")
            return False
    
    def get_user_search_history(self, user_id: int, limit: int = 50) -> List[Dict]:
        """Get user's search history"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, image_name, predicted_class, confidence, all_predictions, search_date
            FROM search_history
            WHERE user_id = ?
            ORDER BY search_date DESC
            LIMIT ?
        ''', (user_id, limit))
        
        results = cursor.fetchall()
        conn.close()
        
        history = []
        for row in results:
            history.append({
                'id': row[0],
                'image_name': row[1],
                'predicted_class': row[2],
                'confidence': row[3],
                'all_predictions': row[4],
                'search_date': row[5]
            })
        
        return history
    
    def get_user_stats(self, user_id: int) -> Dict:
        """Get user statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Total searches
        cursor.execute('SELECT COUNT(*) FROM search_history WHERE user_id = ?', (user_id,))
        total_searches = cursor.fetchone()[0]
        
        # Most recent search
        cursor.execute('''
            SELECT search_date FROM search_history 
            WHERE user_id = ? 
            ORDER BY search_date DESC 
            LIMIT 1
        ''', (user_id,))
        last_search = cursor.fetchone()
        last_search_date = last_search[0] if last_search else None
        
        # Most common prediction
        cursor.execute('''
            SELECT predicted_class, COUNT(*) as count
            FROM search_history 
            WHERE user_id = ? 
            GROUP BY predicted_class 
            ORDER BY count DESC 
            LIMIT 1
        ''', (user_id,))
        most_common = cursor.fetchone()
        most_common_disease = most_common[0] if most_common else None
        
        conn.close()
        
        return {
            'total_searches': total_searches,
            'last_search_date': last_search_date,
            'most_common_disease': most_common_disease
        }
    
    def delete_search_history_item(self, user_id: int, history_id: int) -> bool:
        """Delete a specific search history item"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                DELETE FROM search_history 
                WHERE id = ? AND user_id = ?
            ''', (history_id, user_id))
            
            conn.commit()
            deleted = cursor.rowcount > 0
            conn.close()
            return deleted
        except Exception as e:
            print(f"Error deleting search history item: {e}")
            return False