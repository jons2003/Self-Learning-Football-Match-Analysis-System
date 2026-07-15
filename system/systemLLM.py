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


class SelfLearningFootballAnalyzer:
    """Самообучающаяся система анализа футбола"""

    def __init__(self, llm, embedding_model):
        self.llm = llm
        self.memory = FootballInstructionMemory(embedding_model)
        self.performance_history = []

    def _create_dynamic_prompt(self, match_data: Dict, relevant_instructions: List[Tuple[str, Dict]]) -> PromptTemplate:
        """Создание динамического промпта на основе релевантных инструкций"""

        instructions_text = "\n".join([f"- {inst[0]}" for inst in relevant_instructions])

        template = """
ТЫ - САМООБУЧАЮЩАЯСЯ СИСТЕМА АНАЛИЗА ФУТБОЛА

РЕЛЕВАНТНЫЕ ИНСТРУКЦИИ ДЛЯ ДАННОГО МАТЧА:
{instructions_text}

ДАННЫЕ МАТЧА:
- Команды: {team1} vs {team2}
- Турнир: {tournament}
- Стадия сезона: {season_stage}
- Статистика: {current_stats}
- Коэффициенты: {bookmaker_odds}
- Дополнительные факторы: {additional_factors}

ИНСТРУКЦИЯ ПО АНАЛИЗУ:
1. Примени ВСЕ релевантные инструкции выше
2. Сфокусируйся на 2-3 самых важных факторах для этого матча
3. Определи value bets на основе разницы реальной и букмекерской вероятности

ФОРМАТ ОТВЕТА (JSON):
{{
    "main_prediction": "победа_хозяев/ничья/победа_гостей",
    "confidence": 0.85,
    "key_factors": ["фактор1", "фактор2"],
    "value_bets": [
        {{
            "type": "исход/тотал/фора",
            "bet": "конкретная ставка",
            "odds": 2.10,
            "value_reason": "обоснование ценности"
        }}
    ],
    "used_instruction_ids": ["id1", "id2"]
}}

АНАЛИЗ:
"""

        return PromptTemplate(
            template=template,
            input_variables=[
                "team1", "team2", "tournament", "season_stage",
                "current_stats", "bookmaker_odds", "additional_factors"
            ],
            partial_variables={"instructions_text": instructions_text}
        )

    def analyze_match(self, match_data: Dict) -> Dict:
        """Анализ матча с динамическим подбором инструкций"""

        # Формируем запрос для поиска релевантных инструкций
        search_query = f"""
        {match_data['team1']} {match_data['team2']} {match_data['tournament']} 
        {match_data['season_stage']} {match_data.get('additional_factors', '')}
        """

        # Ищем релевантные инструкции
        relevant_instructions = self.memory.find_relevant_instructions(search_query, k=8)

        # Создаем и выполняем промпт
        prompt = self._create_dynamic_prompt(match_data, relevant_instructions)
        chain = LLMChain(llm=self.llm, prompt=prompt)

        response = chain.run(**match_data)

        # Парсим результат
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            result = json.loads(response[start_idx:end_idx])

            # Сохраняем использованные инструкции
            result["_used_instructions"] = relevant_instructions

            return result
        except Exception as e:
            return {
                "error": f"Ошибка парсинга: {str(e)}",
                "raw_response": response,
                "_used_instructions": relevant_instructions
            }

    def learn_from_result(self, match_data: Dict, prediction: Dict, actual_result: Dict):
        """Обучение на основе реального результата матча"""

        # Проверяем точность основного прогноза
        predicted_winner = prediction.get("main_prediction")
        actual_winner = actual_result.get("winner")

        is_correct = (predicted_winner == actual_winner)

        # Обновляем успешность использованных инструкций
        used_instructions = prediction.get("_used_instructions", [])
        for instruction, metadata in used_instructions:
            instruction_id = metadata.get("id")
            self.memory.update_instruction_success(instruction_id, is_correct)

        # Если прогноз был неверным, генерируем новую инструкцию
        if not is_correct:
            new_instruction = self._generate_new_instruction(
                match_data, prediction, actual_result
            )
            self.memory.add_instruction(new_instruction, {
                "type": "learned",
                "success_count": 0,
                "source_match": f"{match_data['team1']}_vs_{match_data['team2']}"
            })

        # Сохраняем в историю
        self.performance_history.append({
            "match": f"{match_data['team1']} vs {match_data['team2']}",
            "prediction": predicted_winner,
            "actual": actual_winner,
            "correct": is_correct,
            "timestamp": actual_result.get("timestamp")
        })

    def _generate_new_instruction(self, match_data: Dict, prediction: Dict, actual_result: Dict) -> str:
        """Генерация новой инструкции на основе ошибки"""

        learning_prompt = """
ИЗВЛЕЧЕНИЕ НОВОГО ЗНАНИЯ ИЗ ОШИБКИ:

ДАННЫЕ МАТЧА:
- {team1} vs {team2}, {tournament}, {season_stage}
- Статистика: {current_stats}
- Прогноз: {prediction}
- Реальный результат: {actual_result}

Проанализируй, какие факторы были упущены в анализе. 
Сформулируй КОНКРЕТНУЮ ИНСТРУКЦИЮ для будущих аналогичных матчей.

Формат инструкции:
- Четкая и практичная
- Максимум 2 предложения
- Фокусировка на конкретном аспекте анализа

НОВАЯ ИНСТРУКЦИЯ:
"""

        prompt = PromptTemplate.from_template(learning_prompt)
        chain = LLMChain(llm=self.llm, prompt=prompt)

        response = chain.run(
            team1=match_data['team1'],
            team2=match_data['team2'],
            tournament=match_data['tournament'],
            season_stage=match_data['season_stage'],
            current_stats=match_data['current_stats'],
            prediction=json.dumps(prediction, ensure_ascii=False),
            actual_result=json.dumps(actual_result, ensure_ascii=False)
        )

        return response.strip()

    def get_system_stats(self) -> Dict:
        """Получение статистики системы"""
        total_instructions = len(self.memory.instructions)
        successful_instructions = sum(
            1 for meta in self.memory.instruction_metadata
            if meta.get("success_count", 0) > meta.get("usage_count", 1) * 0.5
        )

        return {
            "total_instructions": total_instructions,
            "successful_instructions": successful_instructions,
            "performance_accuracy": len([p for p in self.performance_history if p["correct"]]) / max(
                len(self.performance_history), 1),
            "recent_performance": self.performance_history[-10:] if self.performance_history else []
        }

