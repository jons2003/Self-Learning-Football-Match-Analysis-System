import os
import sqlite3
import json
import re
import logging
from typing import List, Dict, Any
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from pydantic import BaseModel, Field, validator
# import numpy as np
from configs import settings
from prompt import base_prompt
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
    model="deepseek-reasoner",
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

parts = base_prompt.split('----------\n',1)
system = parts[0]
human = parts[1]

# Форматируем шаблон для чат-модели
rag_prompt = ChatPromptTemplate.from_messages(
    [("system", system),
     ("human", human)]) # ← Переменная {match_info} - не подставлена

# Создаем цепочку: промпт → LLM
chain = rag_prompt | llm
# Получаем данные о матче в переменную шаблона
with open('data/line4.txt', 'r', encoding='utf-8') as f:
    match_info = f.read()

# Запускаем цпочку с подставлением переменной в шаблон
response = chain.invoke({
    "match_info": match_info
    # "question": question
})

print(f"Ответ модели:\n{response.content}...")

print("Работа завершена:  ",  time.time()-start)
start = time.time()



# embeddings = OpenAIEmbeddings(
#     api_key=DEEPSEEK_API_KEY,
#     base_url="https://api.deepseek.com/v1",
#     model="text-embedding-ada-002"
# )