import faiss
import numpy as np
import json
import pickle
from typing import List, Dict, Tuple
from langchain.embeddings import OpenAIEmbeddings
from langchain.schema import Document
from langchain.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import hashlib


"""    Ключевые особенности системы:

Динамический подбор инструкций - FAISS ищет наиболее релевантные инструкции для каждого матча
Взвешенное ранжирование - инструкции сортируются по релевантности и успешности
Автоматическое обучение - система генерирует новые инструкции из ошибок
Персистентность - память сохраняется между сессиями
Мониторинг качества - отслеживание точности прогнозов и эффективности инструкций
Преимущества подхода:
Адаптивность - система подстраивается под разные типы матчей
Масштабируемость - тысячи инструкций без потери производительности
Интерпретируемость - видно, какие инструкции влияют на прогноз
Непрерывное улучшение - с каждым матчем система становится точнее
Система будет автоматически накапливать экспертные знания, специфичные для разных лиг, типов матчей и ситуаций, постоянно улучшая качество анализа.
"""


# ПРИМЕР ИСПОЛЬЗОВАНИЯ СИСТЕМЫ
def initialize_football_analyzer(openai_api_key: str):
    """Инициализация системы анализа"""
    from langchain.llms import OpenAI
    from langchain.embeddings import OpenAIEmbeddings

    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    if not DEEPSEEK_API_KEY:
        raise ValueError("DEEPSEEK_API_KEY не найден в переменных окружения")

    # Инициализация модели
    llm = ChatOpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        max_tokens=4096,
        temperature=0.1,
        timeout=180  # Увеличенный таймаут
    )

    embeddings = OpenAIEmbeddings(
        api_key=DEEPSEEK_API_KEY,
        base_url="https://api.deepseek.com/v1",
        model="text-embedding-ada-002"




    return SelfLearningFootballAnalyzer(llm, embeddings)


# ДЕМОНСТРАЦИЯ РАБОТЫ СИСТЕМЫ
def demo_system():
    """Демонстрация работы самообучающейся системы"""

    analyzer = initialize_football_analyzer("your-openai-api-key")

    # Матч 1
    match_1 = {
        "team1": "Сампдория",
        "team2": "Модена",
        "tournament": "Серия B",
        "season_stage": "начало сезона",
        "current_stats": "Сампдория: 40% побед, 1.2 гола/матч\nМодена: 40% побед, 1.9 гола/матч",
        "bookmaker_odds": "П1: 2.25, Х: 3.00, П2: 3.65",
        "additional_factors": "Обе команды провели сильную предсезонку"
    }

    prediction_1 = analyzer.analyze_match(match_1)
    print("ПРОГНОЗ 1:", prediction_1)

    # Реальный результат
    actual_1 = {
        "winner": "ничья",
        "score": "1-1",
        "timestamp": "2024-08-26"
    }

    # Обучение на результате
    analyzer.learn_from_result(match_1, prediction_1, actual_1)

    # Матч 2 - система уже с обновленными знаниями
    match_2 = {
        "team1": "Кернарфон",
        "team2": "Бала Таун",
        "tournament": "Камри Премьер",
        "season_stage": "середина сезона",
        "current_stats": "Кернарфон: 70% побед, 2.8 гола/матч\nБала Таун: 40% побед, 1.0 гол/матч",
        "bookmaker_odds": "П1: 1.47, Х: 4.30, П2: 6.10",
        "additional_factors": "Кернарфон - лидер таблицы"
    }

    prediction_2 = analyzer.analyze_match(match_2)
    print("ПРОГНОЗ 2:", prediction_2)

    # Статистика системы
    stats = analyzer.get_system_stats()
    print("СТАТИСТИКА СИСТЕМЫ:", stats)

    # Сохранение обученной системы
    analyzer.memory.save("football_memory.pkl")

    return analyzer


# ЗАГРУЗКА ОБУЧЕННОЙ СИСТЕМЫ
def load_trained_analyzer(openai_api_key: str, memory_path: str):
    """Загрузка предварительно обученной системы"""
    analyzer = initialize_football_analyzer(openai_api_key)
    analyzer.memory.load(memory_path)
    return analyzer


if __name__ == "__main__":
    # Запуск демо
    trained_analyzer = demo_system()