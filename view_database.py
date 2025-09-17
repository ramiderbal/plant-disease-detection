#!/usr/bin/env python3
import sqlite3
import json
from datetime import datetime

def view_database():
    conn = sqlite3.connect('plant_disease.db')
    conn.row_factory = sqlite3.Row  # This enables column access by name
    cursor = conn.cursor()
    
    print("🌱 Plant Disease Database Viewer")
    print("=" * 50)
    
    # Show Users
    print("\n👥 USERS:")
    print("-" * 30)
    cursor.execute("SELECT * FROM users ORDER BY created_at")
    users = cursor.fetchall()
    
    for user in users:
        print(f"ID: {user['id']}")
        print(f"Username: {user['username']}")
        print(f"Email: {user['email']}")
        print(f"Created: {user['created_at']}")
        print(f"Last Login: {user['last_login'] or 'Never'}")
        print("-" * 30)
    
    # Show Search History Summary
    print("\n🔍 SEARCH HISTORY SUMMARY:")
    print("-" * 40)
    
    cursor.execute("""
        SELECT 
            u.username,
            COUNT(s.id) as total_searches,
            AVG(s.confidence) as avg_confidence,
            MAX(s.search_date) as last_search
        FROM users u 
        LEFT JOIN search_history s ON u.id = s.user_id 
        GROUP BY u.id, u.username
        ORDER BY total_searches DESC
    """)
    
    for row in cursor.fetchall():
        print(f"User: {row['username']}")
        print(f"Total Searches: {row['total_searches']}")
        if row['avg_confidence']:
            print(f"Average Confidence: {row['avg_confidence']:.1%}")
            print(f"Last Search: {row['last_search']}")
        else:
            print("No searches yet")
        print("-" * 20)
    
    # Show Disease Detection Summary
    print("\n🦠 DISEASE DETECTION SUMMARY:")
    print("-" * 40)
    cursor.execute("""
        SELECT 
            predicted_class,
            COUNT(*) as detection_count,
            AVG(confidence) as avg_confidence,
            MAX(confidence) as max_confidence
        FROM search_history 
        GROUP BY predicted_class 
        ORDER BY detection_count DESC
    """)
    
    for row in cursor.fetchall():
        print(f"Disease: {row['predicted_class']}")
        print(f"Detections: {row['detection_count']}")
        print(f"Avg Confidence: {row['avg_confidence']:.1%}")
        print(f"Max Confidence: {row['max_confidence']:.1%}")
        print("-" * 20)
    
    # Show Recent Searches
    print("\n📅 RECENT SEARCHES (Last 5):")
    print("-" * 40)
    cursor.execute("""
        SELECT 
            u.username,
            s.image_name,
            s.predicted_class,
            s.confidence,
            s.search_date
        FROM search_history s
        JOIN users u ON s.user_id = u.id
        ORDER BY s.search_date DESC
        LIMIT 5
    """)
    
    for row in cursor.fetchall():
        print(f"User: {row['username']}")
        print(f"Image: {row['image_name']}")
        print(f"Prediction: {row['predicted_class']}")
        print(f"Confidence: {row['confidence']:.1%}")
        print(f"Date: {row['search_date']}")
        print("-" * 20)
    
    conn.close()

if __name__ == "__main__":
    view_database()