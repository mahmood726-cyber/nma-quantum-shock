import sqlite3
import pandas as pd

DB_PATH = r"C:\Users\user\data\patient_evidence.db"

def inspect():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    print(f"Tables: {tables}")
    
    for table in tables:
        name = table[0]
        print(f"\n--- {name} ---")
        df = pd.read_sql_query(f"SELECT * FROM {name} LIMIT 5", conn)
        print(df)
    conn.close()

if __name__ == "__main__":
    inspect()
