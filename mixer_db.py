import pandas as pd
import sqlite3, os, json
from configs.settings import settings
from db import db

'''
    ПЕрвоначальное создание категорированного списка лиг
'''


def createleaguesTable(file):
    # Создание таблицы со списком лиг по категориям
    a = db.connect(f'''CREATE TABLE IF NOT EXISTS leagues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    league_name TEXT NOT NULL,
    country TEXT NOT NULL,
    level TEXT NOT NULL,
    stage TEXT NOT NULL);''', file)
    print(a)


dayly_dataDir = '/home/rag_servak/data/'
llm_dataDir = '/home/LLM_selfLearning/data/'
llm_dataFile = llm_dataDir + 'database.db'
json_leagues = llm_dataDir + 'leagues.json'
conn_llm = sqlite3.connect(llm_dataFile)

# Создаем таблицу списка лиг
createleaguesTable(llm_dataFile)

# Чтение списка матчей из файла в каталоге данных
db_leagues = pd.read_sql('''SELECT league_name  FROM leagues''', conn_llm)['league_name'].tolist()
print(f"Всего лиг в database.db - {len(db_leagues)}")

# Чтение списка матчей из файлов в каталоге ежедневных данных
df = pd.DataFrame()
for f in os.scandir(dayly_dataDir):
    try:
        if f.name.split('.')[1] == 'db':
            conn_dayly = sqlite3.connect(dayly_dataDir + f.name)
            df = pd.concat([df, pd.read_sql('''SELECT league FROM matches''', conn_dayly)])
            conn_dayly.close()
    except: pass
new_leagues = df['league'].unique().tolist()
print(f"Всего лиг в файлах - {len(new_leagues)}")

# Выбираем лиги, которые отсутствуют в database.db
diff_leagues = list(set(new_leagues) - set(db_leagues))


with open(llm_dataDir + 'league.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(diff_leagues))


print(f'''В файл со списком новых лиг  /home/LLM_selfLearning/data/league.txt успешно сохранено {len(diff_leagues)} лиг
Прикрепите файл к чату deepseek, скопируйте промпт из /prompts/clf_ligue.py в чат
Полученные данные сохраните в файл /data/leagues.json''')
while input("Нажмите ENTER, когда будете готовы продолжать ....") == False:
    pass

"""Сохраняем данные из JSON в SQLite базу"""

with open(json_leagues, 'r', encoding='utf-8') as f:
        data = json.load(f)
records = [(item['league'], item['country'], item['level'], item['stage']) for item in data]
conn_llm.executemany('''INSERT INTO leagues (league_name, country, level, stage) VALUES (?, ?, ?, ?)''', records)
conn_llm.commit()
conn_llm.close()
print(f"Пакетно сохранено {len(records)} записей в {llm_dataFile}")

