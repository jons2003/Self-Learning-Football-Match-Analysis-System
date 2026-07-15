import os
import sqlite3
import json
import re
import logging
from typing import List, Dict, Any

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from pydantic import BaseModel, Field, validator
# import numpy as np
from configs import settings
from bests.prompts.clf_league import league_clf
import time
import dotenv

dotenv.load_dotenv()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

if not DEEPSEEK_API_KEY:
    raise ValueError("DEEPSEEK_API_KEY не найден в переменных окружения")

start = time.time()

# Инициализация модели
llm = ChatOpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com/v1",
    model="deepseek-chat",
    max_tokens=4096,
    temperature=0.0,
    top_p=0.95,
    seed=42,
    timeout=180,   # Увеличенный таймаут
    # Добавляем дополнительные параметры для стабильности
    request_timeout=200,
    max_retries=2
)
print("Инициализация модели завершена:  ",  time.time()-start)
start = time.time()

parts = league_clf.split('----------\n',1)
system = parts[0]
human = parts[1]

# Форматируем шаблон для чат-модели
rag_prompt = ChatPromptTemplate.from_messages(
    [("system", system),
     ("human", human)]) # ← Переменная {match_info} - не подставлена

# Создаем цепочку: промпт → LLM
chain = rag_prompt | llm
# Получаем данные о лигах в переменную шаблона
league_info = ''
with open('../data/league.txt', 'r', encoding='utf-8') as f:
    i = 0
    for league in f.readlines():
        if i < 90:
            i += 1
            continue
        if i == 100:
            break
        i += 1
        league_info += league



# Запускаем цпочку с подставлением переменной в шаблон
response = chain.invoke({
    "leagues": league_info
    # "question": question
})

import json
import pandas as pd


def safe_llm_json_to_dataframe(response_content):
    """
    Безопасно преобразует JSON ответ LLM в DataFrame
    """
    try:
        # Очистка контента
        content = response_content.strip()

        # Удаляем markdown обертку
        if content.startswith('```json'):
            content = content[7:].strip()
        if content.endswith('```'):
            content = content[:-3].strip()

        # Парсим JSON
        data = json.loads(content)

        # Создаем DataFrame
        df = pd.DataFrame(data)

        # Переименовываем колонку 'league' в 'tournament_name' если нужно
        if 'league' in df.columns:
            df = df.rename(columns={'league': 'tournament_name'})

        return df

    except json.JSONDecodeError as e:
        print(f"Ошибка парсинга JSON: {e}")
        print(f"Очищенный контент: {repr(content)}")
        return pd.DataFrame()
    except Exception as e:
        print(f"Общая ошибка: {e}")
        return pd.DataFrame()


df = safe_llm_json_to_dataframe(response.content)
df.to_sql()
print(df.to_string())

# print(f"Ответ модели:\n{response.content}...")
# print()



# path = '/home/rag_servak/data/'
# def connect(query=None, param=None, file='/home/rag_servak/data/database.db'):
#     with sqlite3.connect(file) as db:
#         cursor = db.execute(query, param)
#         db.commit()
#         result = cursor.fetchall()
#         return result
# connect(f'''CREATE TABLE IF NOT EXISTS leagues (league, country, level, stage)''')
# connect('''INSERT INTO leagues (country, level, stage) VALUES (?, ?, ?)''')


print("Работа завершена:  ",  time.time()-start)
start = time.time()