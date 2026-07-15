import re
import sys
from pathlib import Path
# Добавляем путь к папке db в sys.path
sys.path.append(str(Path(__file__).parent))
import sqlite3


def connect(query:str, file:str, param=None):
    with sqlite3.connect(file) as db:
        cursor = db.execute(query, param) if param else db.execute(query)
        db.commit()
        result = cursor.fetchall()
        return result

async def create_dynamic_table(table:str, columns:dict, file:str):
    columns_def = ', '.join([f'{col} {dtype}' for col, dtype in columns.items()])
    await connect(f'''CREATE TABLE IF NOT EXISTS {table} ({columns_def})''', file)

async def insert_matches(file: str, table: str, data: dict):
    model_class = getattr(queries, file.split('/')[-2].capitalize())
    # Создания словаря номеров столбцов по названию
    col_nums = {}
    [col_nums.setdefault(key, num) for num, key in enumerate(model_class.columns.keys())]
    # Генерация SQL-запроса
    columns = ', '.join(col_nums.keys())
    placeholders = ', '.join(['?' for _ in col_nums])
    query = f'INSERT INTO {table} ({columns}) VALUES ({placeholders})'
    # Создание списка данных по номерам столбцов
    data_list = [None] * len(col_nums.keys())
    for key, val in data.items():
        if key in col_nums:
            index = col_nums[key]
            data_list.pop(index)
            data_list.insert(index, val)
    await connect(query, file, data_list)

async def insert_matches_summary(file: str, table: str, data: dict):
    print(file)
    model_class = getattr(queries, file.split('/')[-2].capitalize())
    # Создания словаря номеров столбцов по названию
    col_nums = {}
    [col_nums.setdefault(key, num) for num, key in enumerate(model_class.columns_summary.keys())]
    # Генерация SQL-запроса
    columns = ', '.join(col_nums.keys())
    placeholders = ', '.join(['?' for _ in col_nums])
    query = f'INSERT INTO {table} ({columns}) VALUES ({placeholders})'
    # Создание списка данных по номерам столбцов
    data_list = [None] * len(col_nums.keys())
    for key, val in data.items():
        if key in col_nums:
            index = col_nums[key]
            data_list.pop(index)
            data_list.insert(index, val)
    await connect(query, file, data_list)


async def update_stat(file: str, table: str, record: dict):
    id = record.pop("id", None)
    tourn = record.pop('tourn', None)
    query = f'''UPDATE matches SET tourn = ? WHERE id= ?'''
    await connect(query, file, (tourn, id))
    print(record)
    query_string = ', '.join([f'{key} = {value}' for key, value in record.items()])
    query = f'UPDATE {table} SET {query_string} WHERE id = {id}'
    print(query)
    await connect(query, file)

async def update_res(file: str, table: str, record: dict):
    print("Эапись в БД.....")
    query = f'''UPDATE matches SET h_res = ?,  g_res = ?  WHERE host = ? AND guest = ?'''
    await connect(query, file, (record['h_res'], record['g_res'], record['host'],record['guest']))
    print("Эапись в БД окончена")

    union_results = '''
    CREATE TABLE combi AS
    SELECT t1.id, t1.date, t1.league, t1.host, t1.guest, t1.h_res, t1.g_res, t1.b1,t1.bX, t1.b2, t2.underdog, t2.book_odds, t2.book_prob, t2.model_prob, t2.confidence,t2.error_score, 
t2.recommendation FROM matches as t1 INNER JOIN analysis_results as t2
ON t1.host = t2.host AND t1.guest = t2.guest
                    '''
