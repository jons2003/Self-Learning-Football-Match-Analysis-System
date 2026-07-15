import faiss
import numpy as np
import json
import pickle
import hashlib
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.llms import LlamaCpp

class ValidatedInstructionMemory:
    """Память инструкций с системой валидации и коррекции"""
    
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
        self.vector_store = None
        self.instructions = []
        self.instruction_metadata = []
        self.failed_instructions = {}
        self.correction_history = []
        self.instruction_validation_threshold = 3
        self._initialize_base_instructions()
    
    def _initialize_base_instructions(self):
        """Базовые инструкции для старта системы"""
        base_instructions = [
            "Анализируй текущую форму команд, а не исторические достижения",
            "Учитывай мотивацию команд в контексте турнирного положения",
            "Обращай внимание на сыгранность состава в начале сезона",
            "Выявляй разрыв между букмекерской оценкой и реальной силой команд",
            "Учитывай домашний фактор для разных лиг и турниров",
            "Внимательно анализируй статистику последних 5-10 матчей",
            "Учитывай травмы и дисквалификации ключевых игроков",
            "Обращай внимание на тактические особенности команд"
        ]
        
        for instruction in base_instructions:
            self.add_instruction(instruction, {
                "type": "base", 
                "success_count": 1,
                "usage_count": 1,
                "success_rate": 1.0
            })
    
    def add_instruction(self, instruction: str, metadata: Dict):
        """Добавление новой инструкции в память"""
        instruction_id = hashlib.md5(instruction.encode()).hexdigest()
        
        # Проверяем, нет ли уже такой инструкции
        for existing_inst in self.instructions:
            if hashlib.md5(existing_inst.encode()).hexdigest() == instruction_id:
                return
        
        self.instructions.append(instruction)
        self.instruction_metadata.append({
            **metadata,
            "id": instruction_id,
            "created_date": datetime.now().isoformat()
        })
        
        self._rebuild_vector_store()
    
    def _rebuild_vector_store(self):
        """Перестроение векторного хранилища"""
        if self.instructions:
            self.vector_store = FAISS.from_texts(
                self.instructions, 
                self.embedding_model,
                metadatas=self.instruction_metadata
            )
    
    def find_relevant_instructions(self, query: str, k: int = 8) -> List[Tuple[str, Dict]]:
        """Поиск наиболее релевантных инструкций для конкретного матча"""
        if not self.vector_store:
            return []
        
        # Поиск по схожести
        docs = self.vector_store.similarity_search(query, k=k*2)
        
        # Фильтрация и ранжирование
        scored_instructions = []
        for doc in docs:
            metadata = doc.metadata
            success_rate = metadata.get("success_rate", 0.5)
            usage_count = metadata.get("usage_count", 1)
            
            # Базовый score от векторного поиска
            base_score = 1.0 - (docs.index(doc) / len(docs))
            
            # Score успешности (инструкции с высокой успешностью получают бонус)
            success_score = success_rate * 0.4
            
            # Score надежности (инструкции с большим количеством использований надежнее)
            reliability_score = min(usage_count / 10, 1.0) * 0.2
            
            # Штраф для часто проваливающихся инструкций
            failure_penalty = 0.0
            if metadata["id"] in self.failed_instructions:
                failure_penalty = self.failed_instructions[metadata["id"]] * 0.1
            
            total_score = base_score + success_score + reliability_score - failure_penalty
            
            scored_instructions.append((doc.page_content, metadata, total_score))
        
        # Сортируем по итоговому score
        scored_instructions.sort(key=lambda x: x[2], reverse=True)
        
        # Обновляем счетчики использования
        for content, metadata, _ in scored_instructions[:k]:
            metadata["usage_count"] = metadata.get("usage_count", 0) + 1
        
        return [(content, metadata) for content, metadata, _ in scored_instructions[:k]]
    
    def update_instruction_success(self, instruction_id: str, success: bool, match_context: Dict, llm):
        """Расширенное обновление успешности с валидацией"""
        
        for i, metadata in enumerate(self.instruction_metadata):
            if metadata.get("id") == instruction_id:
                metadata["usage_count"] = metadata.get("usage_count", 0) + 1
                
                if success:
                    metadata["success_count"] = metadata.get("success_count", 0) + 1
                    # Сбрасываем счетчик неудач при успехе
                    self.failed_instructions.pop(instruction_id, None)
                else:
                    # Увеличиваем счетчик неудач
                    current_failures = self.failed_instructions.get(instruction_id, 0) + 1
                    self.failed_instructions[instruction_id] = current_failures
                    
                    # Если инструкция постоянно проваливается - корректируем ее
                    if current_failures >= 2 and metadata.get("usage_count", 0) >= self.instruction_validation_threshold:
                        self._correct_failing_instruction(instruction_id, metadata, match_context, llm)
                
                # Пересчитываем успешность
                metadata["success_rate"] = metadata.get("success_count", 0) / max(metadata.get("usage_count", 1), 1)
                break
    
    def _correct_failing_instruction(self, instruction_id: str, metadata: Dict, match_context: Dict, llm):
        """Коррекция постоянно проваливающейся инструкции"""
        
        current_instruction = None
        instruction_index = -1
        
        # Находим текущую инструкцию
        for i, (inst, meta) in enumerate(zip(self.instructions, self.instruction_metadata)):
            if meta.get("id") == instruction_id:
                current_instruction = inst
                instruction_index = i
                break
        
        if not current_instruction:
            return
        
        # Генерируем корректировку
        correction_prompt = PromptTemplate(
            template="""
            ИНСТРУКЦИЯ ДЛЯ КОРРЕКЦИИ:
            
            Текущая проблемная инструкция: "{failed_instruction}"
            
            Контекст последнего провала:
            - Матч: {team1} vs {team2}
            - Турнир: {tournament}
            - Стадия сезона: {season_stage}
            - Успешность инструкции: {success_rate}%
            - Использовалась: {usage_count} раз
            
            Дополнительная информация:
            {additional_factors}
            
            Проанализируй, почему инструкция не сработала и предложи КОРРЕКТИРОВКУ.
            Новая инструкция должна быть более точной и учитывать выявленные проблемы.
            
            Исправленная инструкция:
            """,
            input_variables=["failed_instruction", "team1", "team2", "tournament", 
                           "season_stage", "success_rate", "usage_count", "additional_factors"]
        )
        
        correction_chain = LLMChain(llm=llm, prompt=correction_prompt)
        
        corrected_instruction = correction_chain.run(
            failed_instruction=current_instruction,
            team1=match_context.get('team1', ''),
            team2=match_context.get('team2', ''),
            tournament=match_context.get('tournament', ''),
            season_stage=match_context.get('season_stage', ''),
            success_rate=round(metadata.get("success_rate", 0) * 100, 1),
            usage_count=metadata.get("usage_count", 0),
            additional_factors=match_context.get('additional_factors', '')
        )
        
        # Очищаем и форматируем инструкцию
        corrected_instruction = corrected_instruction.strip().split('\n')[0].strip()
        
        # Применяем коррекцию
        if instruction_index != -1 and len(corrected_instruction) > 10:  # Проверяем, что инструкция осмысленная
            old_instruction = self.instructions[instruction_index]
            self.instructions[instruction_index] = corrected_instruction
            
            # Сбрасываем статистику для корректированной инструкции
            self.instruction_metadata[instruction_index].update({
                "success_count": 1,
                "usage_count": 1,
                "success_rate": 0.5,
                "corrected_from": old_instruction,
                "correction_history": metadata.get("correction_history", []) + [{
                    "timestamp": datetime.now().isoformat(),
                    "old_instruction": old_instruction,
                    "reason": "low_success_rate"
                }]
            })
            
            # Логируем коррекцию
            self.correction_history.append({
                "instruction_id": instruction_id,
                "old_instruction": old_instruction,
                "new_instruction": corrected_instruction,
                "success_rate_before": metadata.get("success_rate", 0),
                "match_context": match_context,
                "timestamp": datetime.now().isoformat()
            })
            
            print(f"🔧 Инструкция скорректирована: {old_instruction} -> {corrected_instruction}")
            
            # Перестраиваем векторное хранилище
            self._rebuild_vector_store()
    
    def cleanup_low_quality_instructions(self, min_success_rate: float = 0.3, min_usage_count: int = 5):
        """Очистка постоянно проваливающихся инструкций"""
        instructions_to_remove = []
        
        for i, metadata in enumerate(self.instruction_metadata):
            usage_count = metadata.get("usage_count", 0)
            success_rate = metadata.get("success_rate", 0)
            
            # Удаляем инструкции, которые использовались достаточно, но показывают низкую успешность
            if (usage_count >= min_usage_count and success_rate < min_success_rate):
                instructions_to_remove.append(i)
        
        # Удаляем в обратном порядке
        for i in sorted(instructions_to_remove, reverse=True):
            removed_instruction = self.instructions[i]
            removed_metadata = self.instruction_metadata[i]
            
            print(f"🗑️ Удалена низкокачественная инструкция: {removed_instruction} "
                  f"(успешность: {removed_metadata.get('success_rate', 0):.1%}, использований: {removed_metadata.get('usage_count', 0)})")
            
            del self.instructions[i]
            del self.instruction_metadata[i]
        
        if instructions_to_remove:
            self._rebuild_vector_store()
            return len(instructions_to_remove)
        return 0
    
    def get_statistics(self) -> Dict:
        """Получение статистики памяти"""
        total_instructions = len(self.instructions)
        if total_instructions == 0:
            return {"total_instructions": 0, "average_success_rate": 0}
        
        base_instructions = [m for m in self.instruction_metadata if m.get("type") == "base"]
        learned_instructions = [m for m in self.instruction_metadata if m.get("type") == "learned"]
        corrective_instructions = [m for m in self.instruction_metadata if m.get("type") == "corrective"]
        
        success_rates = [m.get("success_rate", 0) for m in self.instruction_metadata]
        average_success = sum(success_rates) / len(success_rates)
        
        return {
            "total_instructions": total_instructions,
            "base_instructions": len(base_instructions),
            "learned_instructions": len(learned_instructions),
            "corrective_instructions": len(corrective_instructions),
            "average_success_rate": average_success,
            "recent_corrections": len(self.correction_history[-5:])
        }
    
    def save(self, filepath: str):
        """Сохранение памяти в файл"""
        data = {
            "instructions": self.instructions,
            "metadata": self.instruction_metadata,
            "failed_instructions": self.failed_instructions,
            "correction_history": self.correction_history
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, filepath: str):
        """Загрузка памяти из файла"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.instructions = data["instructions"]
        self.instruction_metadata = data["metadata"]
        self.failed_instructions = data.get("failed_instructions", {})
        self.correction_history = data.get("correction_history", [])
        self._rebuild_vector_store()

class SelfCorrectingFootballAnalyzer:
    """Самоисправляющаяся система анализа футбола"""
    
    def __init__(self, llm, embedding_model):
        self.llm = llm
        self.memory = ValidatedInstructionMemory(embedding_model)
        self.performance_history = []
        self.instruction_quality_threshold = 0.3
    
    def _build_search_query(self, match_data: Dict) -> str:
        """Построение поискового запроса для инструкций"""
        return f"""
        {match_data['team1']} {match_data['team2']} {match_data['tournament']} 
        {match_data['season_stage']} {match_data.get('additional_factors', '')}
        {match_data['current_stats']}
        """
    
    def _create_dynamic_prompt(self, match_data: Dict, relevant_instructions: List[Tuple[str, Dict]]) -> PromptTemplate:
        """Создание динамического промпта на основе релевантных инструкций"""
        
        instructions_text = "\n".join([f"{i+1}. {inst[0]}" for i, inst in enumerate(relevant_instructions)])
        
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
    "analysis_notes": "ключевые выводы анализа"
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
        search_query = self._build_search_query(match_data)
        
        # Ищем релевантные инструкции
        relevant_instructions = self.memory.find_relevant_instructions(search_query, k=6)
        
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
            result["_search_query"] = search_query
            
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
            
            # Создаем расширенный контекст для валидации
            validation_context = {
                **match_data,
                "actual_result": actual_result,
                "prediction": prediction
            }
            
            self.memory.update_instruction_success(instruction_id, is_correct, validation_context, self.llm)
        
        # Если прогноз был неверным, анализируем причины
        if not is_correct:
            self._analyze_failure(match_data, prediction, actual_result, used_instructions)
        
        # Периодическая очистка низкокачественных инструкций
        if len(self.performance_history) % 10 == 0:  # Каждые 10 матчей
            removed_count = self.memory.cleanup_low_quality_instructions()
            if removed_count > 0:
                print(f"🧹 Удалено {removed_count} низкокачественных инструкций")
        
        # Сохраняем в историю
        self.performance_history.append({
            "match": f"{match_data['team1']} vs {match_data['team2']}",
            "prediction": predicted_winner,
            "actual": actual_winner,
            "correct": is_correct,
            "used_instructions_count": len(used_instructions),
            "confidence": prediction.get("confidence", 0),
            "timestamp": datetime.now().isoformat()
        })
    
    def _analyze_failure(self, match_data: Dict, prediction: Dict, actual_result: Dict, used_instructions: List):
        """Глубокий анализ причин неудачного прогноза"""
        
        # Анализируем, были ли использованы проблемные инструкции
        low_success_instructions = [
            (inst, meta) for inst, meta in used_instructions 
            if meta.get("success_rate", 1.0) < self.instruction_quality_threshold
        ]
        
        if low_success_instructions:
            # Генерируем корректирующую инструкцию
            failure_analysis_prompt = PromptTemplate(
                template="""
                АНАЛИЗ СИСТЕМНОЙ ОШИБКИ:
                
                Матч: {team1} vs {team2}
                Турнир: {tournament}
                Проблемные инструкции: {problem_instructions}
                Прогноз: {prediction}
                Реальный результат: {actual_result}
                
                Проблема: Система использовала инструкции с низкой успешностью.
                Задача: Создать новую, более точную инструкцию, которая исправит системную ошибку.
                
                Новая инструкция должна быть конкретной и полезной для будущих аналогичных матчей.
                
                НОВАЯ ИНСТРУКЦИЯ:
                """,
                input_variables=["team1", "team2", "tournament", "problem_instructions", "prediction", "actual_result"]
            )
            
            chain = LLMChain(llm=self.llm, prompt=failure_analysis_prompt)
            
            new_instruction = chain.run(
                team1=match_data['team1'],
                team2=match_data['team2'],
                tournament=match_data['tournament'],
                problem_instructions=str([inst for inst, meta in low_success_instructions]),
                prediction=json.dumps(prediction, ensure_ascii=False),
                actual_result=json.dumps(actual_result, ensure_ascii=False)
            )
            
            # Очищаем и добавляем инструкцию
            new_instruction = new_instruction.strip().split('\n')[0].strip()
            if len(new_instruction) > 15:  # Проверяем, что инструкция осмысленная
                self.memory.add_instruction(new_instruction, {
                    "type": "corrective",
                    "success_count": 0,
                    "usage_count": 0,
                    "success_rate": 0.5,
                    "source_match": f"{match_data['team1']}_vs_{match_data['team2']}",
                    "purpose": "Коррекция системной ошибки",
                    "replaces_low_success": [meta.get("id") for _, meta in low_success_instructions]
                })
                print(f"📝 Добавлена корректирующая инструкция: {new_instruction}")
        else:
            # Стандартная генерация новой инструкции из ошибки
            new_instruction = self._generate_new_instruction(match_data, prediction, actual_result)
            if new_instruction and len(new_instruction) > 15:
                self.memory.add_instruction(new_instruction, {
                    "type": "learned",
                    "success_count": 0,
                    "usage_count": 0,
                    "success_rate": 0.5,
                    "source_match": f"{match_data['team1']}_vs_{match_data['team2']}"
                })
    
    def _generate_new_instruction(self, match_data: Dict, prediction: Dict, actual_result: Dict) -> str:
        """Генерация новой инструкции на основе ошибки"""
        
        learning_prompt = PromptTemplate(
            template="""
            ИЗВЛЕЧЕНИЕ НОВОГО ЗНАНИЯ ИЗ ОШИБКИ:

            ДАННЫЕ МАТЧА:
            - {team1} vs {team2}, {tournament}, {season_stage}
            - Статистика: {current_stats}
            - Прогноз: {prediction}
            - Реальный результат: {actual_result}

            Проанализируй, какие факторы были упущены в анализе. 
            Сформулируй КОНКРЕТНУЮ ИНСТРУКЦИЮ для будущих аналогичных матчей.

            Инструкция должна быть:
            - Четкой и практичной
            - Максимум 2 предложения
            - Фокусироваться на конкретном аспекте анализа

            НОВАЯ ИНСТРУКЦИЯ:
            """,
            input_variables=["team1", "team2", "tournament", "season_stage", 
                           "current_stats", "prediction", "actual_result"]
        )
        
        chain = LLMChain(llm=self.llm, prompt=learning_prompt)
        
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
        memory_stats = self.memory.get_statistics()
        
        if not self.performance_history:
            return {**memory_stats, "performance_accuracy": 0, "total_matches": 0}
        
        correct_predictions = len([p for p in self.performance_history if p["correct"]])
        total_matches = len(self.performance_history)
        accuracy = correct_predictions / total_matches
        
        recent_performance = self.performance_history[-10:] if len(self.performance_history) >= 10 else self.performance_history
        recent_accuracy = len([p for p in recent_performance if p["correct"]]) / len(recent_performance) if recent_performance else 0
        
        return {
            **memory_stats,
            "total_matches": total_matches,
            "correct_predictions": correct_predictions,
            "performance_accuracy": accuracy,
            "recent_accuracy": recent_accuracy,
            "average_confidence": np.mean([p.get("confidence", 0) for p in self.performance_history]) if self.performance_history else 0
        }
    
    def save(self, filepath: str):
        """Сохранение системы"""
        self.memory.save(filepath)
        
        # Сохраняем историю производительности отдельно
        history_file = filepath.replace('.pkl', '_history.json')
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(self.performance_history, f, ensure_ascii=False, indent=2)
    
    def load(self, filepath: str):
        """Загрузка системы"""
        self.memory.load(filepath)
        
        # Загружаем историю производительности
        history_file = filepath.replace('.pkl', '_history.json')
        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                self.performance_history = json.load(f)
        except FileNotFoundError:
            self.performance_history = []

# ФУНКЦИИ ИНИЦИАЛИЗАЦИИ
def initialize_football_analyzer(model_path: str = None, use_cpu: bool = True):
    """Инициализация системы с локальными моделями"""
    
    # Инициализация эмбеддингов
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # Инициализация LLM
    if model_path:
        llm = LlamaCpp(
            model_path=model_path,
            temperature=0.1,
            max_tokens=2000,
            n_ctx=4096,
            n_gpu_layers=0 if use_cpu else 40,
            verbose=False
        )
    else:
        # Заглушка для тестирования
        class MockLLM:
            def __call__(self, prompt):
                return '{"main_prediction": "ничья", "confidence": 0.7, "key_factors": ["тест"], "value_bets": []}'
        llm = MockLLM()
    
    return SelfCorrectingFootballAnalyzer(llm, embeddings)

# ДЕМОНСТРАЦИЯ РАБОТЫ СИСТЕМЫ
def demonstrate_self_correction():
    """Демонстрация системы самоисправления"""
    
    print("🚀 Инициализация самообучающейся системы анализа футбола...")
    analyzer = initialize_football_analyzer()
    
    # Тестовые матчи для демонстрации обучения
    test_matches = [
        {
            "match_data": {
                "team1": "Сампдория", "team2": "Модена",
                "tournament": "Серия B", "season_stage": "начало сезона",
                "current_stats": "Сампдория: 4 победы/4 ничьи/2 поражения, Модена: 4/2/4",
                "bookmaker_odds": "П1: 2.25, Х: 3.00, П2: 3.65",
                "additional_factors": "Обе команды провели сильную предсезонку, равные силы"
            },
            "actual_result": {"winner": "ничья", "score": "1-1"}
        },
        {
            "match_data": {
                "team1": "Кернарфон", "team2": "Бала Таун", 
                "tournament": "Камри Премьер", "season_stage": "середина сезона",
                "current_stats": "Кернарфон: 7 побед/1 ничья/2 поражения, Бала Таун: 4/3/3",
                "bookmaker_odds": "П1: 1.47, Х: 4.30, П2: 6.10",
                "additional_factors": "Кернарфон - лидер таблицы, домашний матч"
            },
            "actual_result": {"winner": "победа_хозяев", "score": "2-0"}
        }
    ]
    
    for i, match in enumerate(test_matches):
        print(f"\n--- Матч {i+1}: {match['match_data']['team1']} vs {match['match_data']['team2']} ---")
        
        # Анализ матча
        prediction = analyzer.analyze_match(match["match_data"])
        print(f"📊 Прогноз: {prediction.get('main_prediction', 'N/A')} (уверенность: {prediction.get('confidence', 0)})")
        print(f"🎯 Реальный результат: {match['actual_result']['winner']}")
        
        # Обучение на результате
        analyzer.learn_from_result(match["match_data"], prediction, match["actual_result"])
        
        # Показываем статистику
        stats = analyzer.get_system_stats()
        print(f"📈 Статистика: {stats['correct_predictions']}/{stats['total_matches']} верных прогнозов "
              f"({stats['performance_accuracy']:.1%})")
        print(f"🧠 Инструкций в памяти: {stats['total_instructions']}")
    
    # Финальная статистика
    print("\n" + "="*50)
    print("📊 ФИНАЛЬНАЯ СТАТИСТИКА СИСТЕМЫ")
    print("="*50)
    
    final_stats = analyzer.get_system_stats()
    for key, value in final_stats.items():
        if isinstance(value, float):
            print(f"{key}: {value:.1%}")
        else:
            print(f"{key}: {value}")
    
    # Показываем несколько недавних коррекций
    if analyzer.memory.correction_history:
        print(f"\n🔧 Последние коррекции инструкций:")
        for correction in analyzer.memory.correction_history[-3:]:
            print(f"   - {correction['old_instruction']}")
            print(f"     -> {correction['new_instruction']}")
    
    # Сохранение обученной системы
    analyzer.save("trained_football_analyzer.pkl")
    print(f"\n💾 Система сохранена в trained_football_analyzer.pkl")
    
    return analyzer

def load_trained_analyzer(model_path: str = None):
    """Загрузка предварительно обученной системы"""
    analyzer = initialize_football_analyzer(model_path)
    analyzer.load("trained_football_analyzer.pkl")
    print("🔍 Загружена обученная система анализа")
    return analyzer

if __name__ == "__main__":
    # Запуск демонстрации
    trained_analyzer = demonstrate_self_correction()
    
    # Пример использования обученной системы
    print("\n🎯 ПРИМЕР ИСПОЛЬЗОВАНИЯ ОБУЧЕННОЙ СИСТЕМЫ:")
    
    new_match = {
        "team1": "Торино", "team2": "Удинезе",
        "tournament": "Серия A", "season_stage": "начало сезона", 
        "current_stats": "Торино: 3 победы/2 ничьи/1 поражение, Удинезе: 2/3/1",
        "bookmaker_odds": "П1: 2.10, Х: 3.30, П2: 3.90",
        "additional_factors": "Обе команды в хорошей форме, торинцы дома"
    }
    
    analysis = trained_analyzer.analyze_match(new_match)
    print(f"Анализ матча {new_match['team1']} vs {new_match['team2']}:")
    print(f"Прогноз: {analysis.get('main_prediction')}")
    print(f"Ключевые факторы: {', '.join(analysis.get('key_factors', []))}")