# faiss_service.py
import faiss
import numpy as np
import json
import pickle
import hashlib
import os
import threading
import time
import glob
import shutil
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import logging
from contextlib import asynccontextmanager

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Модели данных для API
class InstructionBase(BaseModel):
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    embedding: Optional[List[float]] = None


class Instruction(InstructionBase):
    id: str
    created_at: datetime
    updated_at: datetime
    vector_index: Optional[int] = None


class SearchQuery(BaseModel):
    query_text: str
    k: int = 10
    filters: Optional[Dict[str, Any]] = None
    use_semantic: bool = True
    use_tags: bool = False
    tag_filter: Optional[List[str]] = None


class SearchResult(BaseModel):
    instruction: Instruction
    similarity_score: float
    semantic_score: float
    tag_score: float
    combined_score: float


class BatchAddRequest(BaseModel):
    instructions: List[InstructionBase]


class UpdateInstructionRequest(BaseModel):
    metadata: Optional[Dict[str, Any]] = None
    tags: Optional[List[str]] = None
    success_count: Optional[int] = None
    usage_count: Optional[int] = None


class SimilarityRequest(BaseModel):
    instruction_id1: str
    instruction_id2: str


class InstructionStats(BaseModel):
    total_instructions: int
    index_size: int
    dimensions: int
    last_updated: datetime
    memory_usage_mb: float
    tag_distribution: Dict[str, int]
    top_tags: List[str]


# Инициализация модели эмбеддингов
EMBEDDING_MODEL = None
FAISS_INDEX = None
INSTRUCTIONS_DB = {}
REVERSE_TAG_INDEX = {}  # tag -> [instruction_ids]
STORAGE_PATH = "/app/data"


def init_embedding_model():
    """Инициализация модели эмбеддингов"""
    global EMBEDDING_MODEL
    if EMBEDDING_MODEL is None:
        logger.info("Загрузка модели эмбеддингов...")
        EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
    return EMBEDDING_MODEL


def get_embedding(text: str) -> np.ndarray:
    """Получение эмбеддинга для текста"""
    model = init_embedding_model()
    embedding = model.encode(text, normalize_embeddings=True)
    return embedding.astype('float32')


class FAISSIndexManager:
    """Менеджер FAISS индекса с поддержкой тегов"""

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions
        self.index = faiss.IndexFlatL2(dimensions)
        self.instruction_to_index = {}  # instruction_id -> index in FAISS
        self.index_to_instruction = {}  # index in FAISS -> instruction_id
        self.next_index = 0

        # Статистика
        self.stats = {
            "total_adds": 0,
            "total_searches": 0,
            "total_updates": 0,
            "last_maintenance": datetime.now()
        }

    def add_instruction(self, instruction_id: str, embedding: np.ndarray) -> int:
        """Добавление инструкции в индекс"""
        if instruction_id in self.instruction_to_index:
            raise ValueError(f"Instruction {instruction_id} already exists")

        # Проверяем размерность
        if embedding.shape[0] != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, got {embedding.shape[0]}")

        # Добавляем в FAISS
        self.index.add(np.array([embedding]))
        idx = self.next_index
        self.instruction_to_index[instruction_id] = idx
        self.index_to_instruction[idx] = instruction_id
        self.next_index += 1
        self.stats["total_adds"] += 1

        return idx

    def update_instruction(self, instruction_id: str, new_embedding: np.ndarray):
        """Обновление эмбеддинга инструкции"""
        if instruction_id not in self.instruction_to_index:
            raise ValueError(f"Instruction {instruction_id} not found")

        idx = self.instruction_to_index[instruction_id]

        # В FAISS нельзя обновить вектор напрямую, нужно удалить и добавить заново
        # Для простоты оставляем как есть, но можно перестроить индекс
        self.stats["total_updates"] += 1
        logger.warning(f"FAISS doesn't support direct updates for instruction {instruction_id}")

    def remove_instruction(self, instruction_id: str):
        """Удаление инструкции из индекса"""
        if instruction_id not in self.instruction_to_index:
            raise ValueError(f"Instruction {instruction_id} not found")

        # FAISS не поддерживает удаление напрямую, помечаем как удаленное
        idx = self.instruction_to_index[instruction_id]
        del self.instruction_to_index[instruction_id]
        del self.index_to_instruction[idx]

        # В реальной системе нужно перестроить индекс
        logger.warning(f"FAISS doesn't support direct removal. Instruction {instruction_id} marked as deleted.")

    def search(self, query_embedding: np.ndarray, k: int = 10) -> List[Dict]:
        """Поиск похожих инструкций"""
        # Нормализуем запрос
        query_embedding = query_embedding / np.linalg.norm(query_embedding)

        # Поиск в FAISS
        distances, indices = self.index.search(np.array([query_embedding]), k)

        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx in self.index_to_instruction:
                instruction_id = self.index_to_instruction[idx]
                similarity = 1.0 / (1.0 + distance)  # Конвертируем расстояние в схожесть
                results.append({
                    "instruction_id": instruction_id,
                    "similarity": float(similarity),
                    "distance": float(distance),
                    "faiss_index": int(idx)
                })

        self.stats["total_searches"] += 1
        return results

    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Расчет косинусной схожести между двумя эмбеддингами"""
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(embedding1, embedding2) / (norm1 * norm2))

    def get_stats(self) -> Dict:
        """Получение статистики индекса"""
        return {
            **self.stats,
            "total_vectors": self.index.ntotal,
            "dimensions": self.dimensions,
            "index_type": str(type(self.index)),
            "memory_usage_mb": self.index.ntotal * self.dimensions * 4 / (1024 * 1024)
        }


class TagIndexManager:
    """Менеджер индекса по тегам"""

    def __init__(self):
        self.tag_to_instructions = {}  # tag -> set(instruction_ids)
        self.instruction_to_tags = {}  # instruction_id -> set(tags)

    def index_instruction(self, instruction_id: str, tags: List[str]):
        """Индексация инструкции по тегам"""
        if instruction_id not in self.instruction_to_tags:
            self.instruction_to_tags[instruction_id] = set()

        current_tags = set(self.instruction_to_tags[instruction_id])
        new_tags = set(tags)

        # Добавляем новые теги
        for tag in new_tags - current_tags:
            if tag not in self.tag_to_instructions:
                self.tag_to_instructions[tag] = set()
            self.tag_to_instructions[tag].add(instruction_id)

        # Удаляем старые теги
        for tag in current_tags - new_tags:
            if tag in self.tag_to_instructions:
                self.tag_to_instructions[tag].discard(instruction_id)
                if not self.tag_to_instructions[tag]:
                    del self.tag_to_instructions[tag]

        self.instruction_to_tags[instruction_id] = new_tags

    def remove_instruction(self, instruction_id: str):
        """Удаление инструкции из тегового индекса"""
        if instruction_id in self.instruction_to_tags:
            tags = self.instruction_to_tags[instruction_id]
            for tag in tags:
                if tag in self.tag_to_instructions:
                    self.tag_to_instructions[tag].discard(instruction_id)
                    if not self.tag_to_instructions[tag]:
                        del self.tag_to_instructions[tag]
            del self.instruction_to_tags[instruction_id]

    def search_by_tags(self, tags: List[str], operation: str = "AND") -> List[str]:
        """Поиск инструкций по тегам"""
        if not tags:
            return []

        if operation == "AND":
            # Все теги должны присутствовать
            result_set = None
            for tag in tags:
                if tag in self.tag_to_instructions:
                    if result_set is None:
                        result_set = self.tag_to_instructions[tag].copy()
                    else:
                        result_set &= self.tag_to_instructions[tag]
                else:
                    return []
            return list(result_set) if result_set else []

        elif operation == "OR":
            # Хотя бы один тег должен присутствовать
            result_set = set()
            for tag in tags:
                if tag in self.tag_to_instructions:
                    result_set |= self.tag_to_instructions[tag]
            return list(result_set)

        else:
            raise ValueError(f"Unsupported operation: {operation}")

    def get_tag_stats(self) -> Dict[str, int]:
        """Статистика по тегам"""
        return {tag: len(instructions) for tag, instructions in self.tag_to_instructions.items()}

    def get_top_tags(self, n: int = 10) -> List[Dict[str, any]]:
        """Топ-N самых популярных тегов"""
        tag_counts = self.get_tag_stats()
        sorted_tags = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)
        return [{"tag": tag, "count": count} for tag, count in sorted_tags[:n]]


class InstructionDB:
    """Основная база данных инструкций"""

    def __init__(self, storage_path: str = "/app/data", max_backups: int = 2, max_autobackups: int = 2):
        self.storage_path = storage_path
        self.db_file = os.path.join(storage_path, "faiss_db.pkl")
        self.history_file = os.path.join(storage_path, "history.json")

        # Настройки бэкапов
        self.max_backups = max_backups  # Максимальное количество ручных бэкапов
        self.max_autobackups = max_autobackups  # Максимальное количество авто-бэкапов

        # Флаг для автоматического сохранения
        self._auto_save_enabled = True
        self._last_save_time = None
        self._save_lock = threading.Lock()
        self._changes_since_save = 0

        # Создаем директорию, если не существует
        os.makedirs(storage_path, exist_ok=True)

        self.faiss_manager = FAISSIndexManager()
        self.tag_manager = TagIndexManager()
        self.instructions = {}
        self.performance_history = []
        self._setup_indices()

    def _setup_indices(self):
        """Настройка индексов для быстрого поиска"""
        self.indices = {
            "by_tournament": {},  # tournament -> [instruction_ids]
            "by_season_stage": {},  # season_stage -> [instruction_ids]
            "by_instruction_type": {}  # type -> [instruction_ids]
        }

    def _mark_for_auto_save(self):
        """Пометить базу для автоматического сохранения"""
        if not self._auto_save_enabled:
            return

        self._changes_since_save += 1

        # Сохраняем, если прошло более 10 изменений или 60 секунд с последнего сохранения
        should_save = False

        with self._save_lock:
            current_time = datetime.now()
            if self._last_save_time is None:
                should_save = True
            else:
                time_diff = (current_time - self._last_save_time).total_seconds()
                if self._changes_since_save >= 10 or time_diff >= 60:
                    should_save = True

            if should_save:
                try:
                    self._auto_save()
                except Exception as e:
                    logger.error(f"Ошибка автосохранения: {e}")

    def _cleanup_old_backups(self, backup_type: str = "autobackup"):
        """Удаление старых бэкапов"""
        try:
            if backup_type == "autobackup":
                pattern = os.path.join(self.storage_path, f"{self.db_file}.autobackup.*")
                max_files = self.max_autobackups
                backup_name = "авто-бэкапов"
            else:  # manual backup
                pattern = os.path.join(self.storage_path, "backup_*.pkl")
                max_files = self.max_backups
                backup_name = "ручных бэкапов"

            # Находим все файлы по паттерну
            backup_files = glob.glob(pattern)

            # Если файлов больше максимального количества
            if len(backup_files) > max_files:
                # Сортируем по времени создания (самые старые первыми)
                backup_files.sort(key=os.path.getctime)

                # Удаляем старые файлы, оставляя только последние max_files
                files_to_delete = backup_files[:-max_files]

                for file_path in files_to_delete:
                    try:
                        os.remove(file_path)
                        logger.info(f"Удален старый {backup_name}: {os.path.basename(file_path)}")
                    except Exception as e:
                        logger.error(f"Ошибка удаления {backup_name} {file_path}: {e}")

        except Exception as e:
            logger.error(f"Ошибка очистки {backup_type}: {e}")

    def _auto_save(self):
        """Автоматическое сохранение в фоне"""
        try:
            timestamp = int(time.time())
            backup_file = f"{self.db_file}.autobackup.{timestamp}"

            # Создаем временный файл
            temp_file = f"{backup_file}.tmp"
            self._save_to_file(temp_file)

            # Переименовываем временный файл в финальный
            os.rename(temp_file, backup_file)

            # Очищаем старые авто-бэкапы
            self._cleanup_old_backups("autobackup")

            # После успешного сохранения авто-бэкапа копируем в основной файл
            if os.path.exists(backup_file):
                # Создаем временную копию основного файла
                temp_main = f"{self.db_file}.tmp"
                shutil.copy2(backup_file, temp_main)
                os.rename(temp_main, self.db_file)

            self._last_save_time = datetime.now()
            self._changes_since_save = 0
            logger.debug(f"Автосохранение выполнено: {backup_file}")

        except Exception as e:
            logger.error(f"Ошибка при автосохранении: {e}")

    def _save_to_file(self, filepath: str):
        """Внутренний метод сохранения в файл"""
        data = {
            "instructions": self.instructions,
            "faiss_index": faiss.serialize_index(self.faiss_manager.index),
            "tag_manager": self.tag_manager,
            "indices": self.indices,
            "faiss_mapping": {
                "instruction_to_index": self.faiss_manager.instruction_to_index,
                "index_to_instruction": self.faiss_manager.index_to_instruction,
                "next_index": self.faiss_manager.next_index
            },
            "performance_history": self.performance_history,
            "saved_at": datetime.now().isoformat()
        }

        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def add_instruction(self, instruction_data: InstructionBase) -> Instruction:
        """Добавление новой инструкции"""
        instruction_id = str(
            hashlib.md5(f"{instruction_data.text}_{datetime.now().isoformat()}".encode()).hexdigest()[:16])

        # Генерация эмбеддинга, если не предоставлен
        if instruction_data.embedding is None:
            embedding = get_embedding(instruction_data.text)
        else:
            embedding = np.array(instruction_data.embedding, dtype='float32')

        # Добавление в FAISS индекс
        vector_index = self.faiss_manager.add_instruction(instruction_id, embedding)

        # Создание объекта инструкции
        now = datetime.now()
        instruction = Instruction(
            id=instruction_id,
            text=instruction_data.text,
            metadata=instruction_data.metadata,
            tags=instruction_data.tags,
            embedding=embedding.tolist(),
            created_at=now,
            updated_at=now,
            vector_index=vector_index
        )

        # Сохранение
        self.instructions[instruction_id] = instruction

        # Индексация по тегам
        self.tag_manager.index_instruction(instruction_id, instruction_data.tags)

        # Индексация по метаданным
        self._index_by_metadata(instruction_id, instruction_data.metadata)

        # Пометить для автосохранения
        self._mark_for_auto_save()

        logger.info(f"Добавлена инструкция {instruction_id}")
        return instruction

    def _index_by_metadata(self, instruction_id: str, metadata: Dict):
        """Индексация инструкции по метаданным"""
        # Индексируем по турниру
        if 'tournament' in metadata:
            tournament = metadata['tournament']
            if tournament not in self.indices["by_tournament"]:
                self.indices["by_tournament"][tournament] = set()
            self.indices["by_tournament"][tournament].add(instruction_id)

        # Индексируем по стадии сезона
        if 'season_stage' in metadata:
            season_stage = metadata['season_stage']
            if season_stage not in self.indices["by_season_stage"]:
                self.indices["by_season_stage"][season_stage] = set()
            self.indices["by_season_stage"][season_stage].add(instruction_id)

        # Индексируем по типу инструкции
        if 'type' in metadata:
            inst_type = metadata['type']
            if inst_type not in self.indices["by_instruction_type"]:
                self.indices["by_instruction_type"][inst_type] = set()
            self.indices["by_instruction_type"][inst_type].add(instruction_id)

    def get_instruction(self, instruction_id: str) -> Optional[Instruction]:
        """Получение инструкции по ID"""
        return self.instructions.get(instruction_id)

    def update_instruction(self, instruction_id: str, update_data: UpdateInstructionRequest) -> Optional[Instruction]:
        """Обновление инструкции"""
        if instruction_id not in self.instructions:
            return None

        instruction = self.instructions[instruction_id]

        # Обновление метаданных
        if update_data.metadata is not None:
            instruction.metadata.update(update_data.metadata)

        # Обновление тегов
        if update_data.tags is not None:
            old_tags = instruction.tags.copy()
            instruction.tags = update_data.tags
            self.tag_manager.index_instruction(instruction_id, instruction.tags)

            # Обновление индексов по метаданным, если изменились теги
            if set(old_tags) != set(instruction.tags):
                self._reindex_metadata(instruction_id)

        # Обновление счетчиков
        if update_data.success_count is not None:
            instruction.metadata['success_count'] = update_data.success_count
        if update_data.usage_count is not None:
            instruction.metadata['usage_count'] = update_data.usage_count

        instruction.updated_at = datetime.now()

        # Пометить для автосохранения
        self._mark_for_auto_save()

        logger.info(f"Обновлена инструкция {instruction_id}")
        return instruction

    def _reindex_metadata(self, instruction_id: str):
        """Переиндексация инструкции по метаданным"""
        # Сначала удаляем из всех индексов
        for index_name in self.indices:
            for key in list(self.indices[index_name].keys()):
                self.indices[index_name][key].discard(instruction_id)
                if not self.indices[index_name][key]:
                    del self.indices[index_name][key]

        # Затем добавляем заново
        instruction = self.instructions[instruction_id]
        self._index_by_metadata(instruction_id, instruction.metadata)

    def search_instructions(self, query: SearchQuery) -> List[SearchResult]:
        """Поиск инструкций с гибридным ранжированием"""

        results = []

        # 1. СЕМАНТИЧЕСКИЙ ПОИСК (первичный)
        if query.use_semantic:
            query_embedding = get_embedding(query.query_text)
            semantic_results = self.faiss_manager.search(query_embedding, query.k * 2)

            for result in semantic_results:
                instruction_id = result["instruction_id"]
                if instruction_id in self.instructions:
                    instruction = self.instructions[instruction_id]

                    # Рассчитываем семантический score
                    semantic_score = result["similarity"]

                    # Рассчитываем tag score (если нужен)
                    tag_score = 0.0
                    if query.use_tags and query.tag_filter:
                        instruction_tags = set(instruction.tags)
                        query_tags = set(query.tag_filter)
                        if instruction_tags and query_tags:
                            tag_score = len(instruction_tags & query_tags) / len(query_tags)

                    # Комбинированный score
                    combined_score = (semantic_score * 0.7) + (tag_score * 0.3)

                    # Фильтрация по дополнительным критериям
                    if self._passes_filters(instruction, query.filters):
                        results.append(SearchResult(
                            instruction=instruction,
                            similarity_score=result["distance"],
                            semantic_score=semantic_score,
                            tag_score=tag_score,
                            combined_score=combined_score
                        ))

        # 2. Если нет семантических результатов или нужно только по тегам
        if (not results and query.use_tags) or (not query.use_semantic and query.use_tags):
            if query.tag_filter:
                instruction_ids = self.tag_manager.search_by_tags(query.tag_filter, "OR")
                for instruction_id in instruction_ids[:query.k]:
                    if instruction_id in self.instructions:
                        instruction = self.instructions[instruction_id]

                        # Рассчитываем tag score
                        instruction_tags = set(instruction.tags)
                        query_tags = set(query.tag_filter)
                        tag_score = len(instruction_tags & query_tags) / len(query_tags)

                        if self._passes_filters(instruction, query.filters):
                            results.append(SearchResult(
                                instruction=instruction,
                                similarity_score=0.0,
                                semantic_score=0.0,
                                tag_score=tag_score,
                                combined_score=tag_score
                            ))

        # Сортировка по combined_score
        results.sort(key=lambda x: x.combined_score, reverse=True)

        return results[:query.k]

    def _passes_filters(self, instruction: Instruction, filters: Optional[Dict]) -> bool:
        """Проверка, проходит ли инструкция фильтры"""
        if not filters:
            return True

        for key, value in filters.items():
            if key in instruction.metadata:
                if isinstance(value, list):
                    if instruction.metadata[key] not in value:
                        return False
                elif instruction.metadata[key] != value:
                    return False
            elif key == "tags":
                instruction_tags = set(instruction.tags)
                filter_tags = set(value) if isinstance(value, list) else {value}
                if not instruction_tags.intersection(filter_tags):
                    return False
            else:
                # Если фильтр указан, но поля нет в метаданных - не пропускаем
                return False

        return True

    def batch_add_instructions(self, instructions_data: List[InstructionBase]) -> List[Instruction]:
        """Пакетное добавление инструкций"""
        results = []
        for instruction_data in instructions_data:
            try:
                instruction = self.add_instruction(instruction_data)
                results.append(instruction)
            except Exception as e:
                logger.error(f"Ошибка добавления инструкции: {e}")

        # Пометить для автосохранения
        self._mark_for_auto_save()

        return results

    def calculate_similarity(self, instruction_id1: str, instruction_id2: str) -> Optional[float]:
        """Расчет схожести между двух инструкций"""
        if instruction_id1 not in self.instructions or instruction_id2 not in self.instructions:
            return None

        instr1 = self.instructions[instruction_id1]
        instr2 = self.instructions[instruction_id2]

        if instr1.embedding is None or instr2.embedding is None:
            return None

        embedding1 = np.array(instr1.embedding, dtype='float32')
        embedding2 = np.array(instr2.embedding, dtype='float32')

        return self.faiss_manager.calculate_similarity(embedding1, embedding2)

    def find_similar_to_instruction(self, instruction_id: str, k: int = 5) -> List[SearchResult]:
        """Поиск инструкций, похожих на заданную"""
        if instruction_id not in self.instructions:
            return []

        instruction = self.instructions[instruction_id]
        if instruction.embedding is None:
            return []

        embedding = np.array(instruction.embedding, dtype='float32')
        semantic_results = self.faiss_manager.search(embedding, k + 1)  # +1 чтобы исключить саму инструкцию

        results = []
        for result in semantic_results:
            if result["instruction_id"] != instruction_id:
                similar_instr = self.instructions[result["instruction_id"]]
                results.append(SearchResult(
                    instruction=similar_instr,
                    similarity_score=result["distance"],
                    semantic_score=result["similarity"],
                    tag_score=self._calculate_tag_overlap(instruction, similar_instr),
                    combined_score=result["similarity"]
                ))

        return results[:k]

    def _calculate_tag_overlap(self, instr1: Instruction, instr2: Instruction) -> float:
        """Расчет пересечения тегов"""
        tags1 = set(instr1.tags)
        tags2 = set(instr2.tags)

        if not tags1 or not tags2:
            return 0.0

        return len(tags1 & tags2) / len(tags1 | tags2)

    def get_statistics(self) -> InstructionStats:
        """Получение статистики базы данных"""
        tag_stats = self.tag_manager.get_tag_stats()
        top_tags = self.tag_manager.get_top_tags(5)

        # Расчет использования памяти
        import sys
        memory_usage = sys.getsizeof(self.instructions) + sys.getsizeof(self.indices)
        memory_usage += self.faiss_manager.index.ntotal * self.faiss_manager.dimensions * 4

        return InstructionStats(
            total_instructions=len(self.instructions),
            index_size=self.faiss_manager.index.ntotal,
            dimensions=self.faiss_manager.dimensions,
            last_updated=datetime.now(),
            memory_usage_mb=memory_usage / (1024 * 1024),
            tag_distribution=tag_stats,
            top_tags=[t["tag"] for t in top_tags]
        )

    def save(self, filepath: Optional[str] = None):
        """Сохранение базы на диск"""
        if filepath is None:
            filepath = self.db_file

        try:
            # Создаем временный файл
            temp_file = f"{filepath}.tmp"
            self._save_to_file(temp_file)

            # Переименовываем временный файл в финальный
            os.rename(temp_file, filepath)

            # Если это ручной бэкап (не основной файл), чистим старые бэкапы
            if filepath != self.db_file and "backup_" in os.path.basename(filepath):
                self._cleanup_old_backups("manual")

            logger.info(f"База данных сохранена в {filepath}")
            return filepath

        except Exception as e:
            logger.error(f"Ошибка сохранения базы данных: {e}")
            # Пытаемся удалить временный файл в случае ошибки
            temp_file = f"{filepath}.tmp"
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except:
                    pass
            raise

    def load(self, filepath: Optional[str] = None):
        """Загрузка базы с диска"""
        if filepath is None:
            filepath = self.db_file

        try:
            if not os.path.exists(filepath):
                logger.info(f"Файл базы данных {filepath} не найден, создаем новую базу")
                return

            with open(filepath, 'rb') as f:
                data = pickle.load(f)

            # Восстанавливаем FAISS индекс
            self.faiss_manager.index = faiss.deserialize_index(data["faiss_index"])

            # Восстанавливаем маппинги FAISS
            self.faiss_manager.instruction_to_index = data["faiss_mapping"]["instruction_to_index"]
            self.faiss_manager.index_to_instruction = data["faiss_mapping"]["index_to_instruction"]
            self.faiss_manager.next_index = data["faiss_mapping"]["next_index"]

            # Восстанавливаем остальное
            self.instructions = data["instructions"]
            self.tag_manager = data["tag_manager"]
            self.indices = data["indices"]
            self.performance_history = data.get("performance_history", [])

            logger.info(f"База данных загружена из {filepath}")

        except Exception as e:
            logger.error(f"Ошибка загрузки базы данных: {e}")
            # Создаем новую базу при ошибке загрузки
            self.faiss_manager = FAISSIndexManager()
            self.tag_manager = TagIndexManager()
            self.instructions = {}
            self.indices = self._setup_indices()
            self.performance_history = []

    def enable_auto_save(self, enabled: bool = True):
        """Включить/выключить автоматическое сохранение"""
        self._auto_save_enabled = enabled
        logger.info(f"Автосохранение {'включено' if enabled else 'выключено'}")

    def force_save(self):
        """Принудительное сохранение базы данных"""
        try:
            self.save()
            logger.info("Принудительное сохранение выполнено")
            return True
        except Exception as e:
            logger.error(f"Ошибка принудительного сохранения: {e}")
            return False

    def get_backup_stats(self) -> Dict[str, Any]:
        """Получение статистики по бэкапам"""
        try:
            # Авто-бэкапы
            autobackup_pattern = os.path.join(self.storage_path, f"{self.db_file}.autobackup.*")
            autobackups = glob.glob(autobackup_pattern)
            autobackups.sort(key=os.path.getctime, reverse=True)

            # Ручные бэкапы
            manual_backup_pattern = os.path.join(self.storage_path, "backup_*.pkl")
            manual_backups = glob.glob(manual_backup_pattern)
            manual_backups.sort(key=os.path.getctime, reverse=True)

            return {
                "autobackups_count": len(autobackups),
                "manual_backups_count": len(manual_backups),
                "max_autobackups": self.max_autobackups,
                "max_backups": self.max_backups,
                "latest_autobackup": os.path.basename(autobackups[0]) if autobackups else None,
                "latest_manual_backup": os.path.basename(manual_backups[0]) if manual_backups else None,
                "total_size_mb": sum(os.path.getsize(f) for f in autobackups + manual_backups) / (1024 * 1024)
            }
        except Exception as e:
            logger.error(f"Ошибка получения статистики бэкапов: {e}")
            return {}


# Глобальный экземпляр базы данных
DB = InstructionDB()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Управление жизненным циклом приложения"""
    # Запуск
    logger.info("Запуск FAISS DB сервиса...")

    # Загрузка модели эмбеддингов
    init_embedding_model()

    # Загрузка сохраненной базы
    try:
        DB.load()
        logger.info("База данных загружена успешно")
    except Exception as e:
        logger.error(f"Ошибка загрузки базы: {e}")
        logger.info("Создаем новую базу данных")

    # Запускаем фоновый процесс автосохранения
    auto_save_thread = None

    def auto_save_worker():
        """Фоновый процесс автосохранения"""
        while True:
            try:
                time.sleep(60)  # Проверяем каждую минуту
                if DB._auto_save_enabled and DB._changes_since_save > 0:
                    current_time = datetime.now()
                    if DB._last_save_time:
                        time_diff = (current_time - DB._last_save_time).total_seconds()
                        if time_diff >= 60:  # Прошло больше 60 секунд
                            DB._auto_save()
            except Exception as e:
                logger.error(f"Ошибка в фоновом процессе автосохранения: {e}")
                time.sleep(10)

    try:
        auto_save_thread = threading.Thread(target=auto_save_worker, daemon=True)
        auto_save_thread.start()
        logger.info("Фоновый процесс автосохранения запущен")
    except Exception as e:
        logger.error(f"Не удалось запустить фоновый процесс автосохранения: {e}")

    yield

    # Остановка
    logger.info("Остановка FAISS DB сервиса...")

    # Принудительное сохранение базы перед выходом
    try:
        DB.force_save()
        logger.info("База данных сохранена успешно")
    except Exception as e:
        logger.error(f"Ошибка сохранения базы: {e}")


# Создание FastAPI приложения
app = FastAPI(
    title="FAISS Instruction DB Service",
    description="Микросервис для хранения и поиска инструкций с использованием FAISS и тегов",
    version="1.0.0",
    lifespan=lifespan
)


# Зависимости
def get_db() -> InstructionDB:
    """Получение экземпляра базы данных"""
    return DB


# Эндпоинты
@app.post("/instructions/", response_model=Instruction)
async def add_instruction(
        instruction: InstructionBase,
        background_tasks: BackgroundTasks,
        db: InstructionDB = Depends(get_db)
):
    """Добавление новой инструкции"""
    try:
        result = db.add_instruction(instruction)
        # Добавляем задачу для немедленного сохранения
        background_tasks.add_task(db.force_save)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/instructions/batch/", response_model=List[Instruction])
async def batch_add_instructions(
        request: BatchAddRequest,
        background_tasks: BackgroundTasks,
        db: InstructionDB = Depends(get_db)
):
    """Пакетное добавление инструкций"""
    try:
        results = db.batch_add_instructions(request.instructions)
        # Добавляем задачу для немедленного сохранения
        background_tasks.add_task(db.force_save)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/instructions/{instruction_id}", response_model=Instruction)
async def get_instruction(
        instruction_id: str,
        db: InstructionDB = Depends(get_db)
):
    """Получение инструкции по ID"""
    instruction = db.get_instruction(instruction_id)
    if instruction is None:
        raise HTTPException(status_code=404, detail="Instruction not found")
    return instruction


@app.put("/instructions/{instruction_id}", response_model=Instruction)
async def update_instruction(
        instruction_id: str,
        update_data: UpdateInstructionRequest,
        background_tasks: BackgroundTasks,
        db: InstructionDB = Depends(get_db)
):
    """Обновление инструкции"""
    instruction = db.update_instruction(instruction_id, update_data)
    if instruction is None:
        raise HTTPException(status_code=404, detail="Instruction not found")
    # Добавляем задачу для немедленного сохранения
    background_tasks.add_task(db.force_save)
    return instruction


@app.delete("/instructions/{instruction_id}")
async def delete_instruction(
        instruction_id: str,
        db: InstructionDB = Depends(get_db)
):
    """Удаление инструкции"""
    # В FAISS удаление сложно, обычно помечаем как неактивное
    raise HTTPException(status_code=501, detail="Deletion not implemented for FAISS")


@app.post("/search/", response_model=List[SearchResult])
async def search_instructions(
        query: SearchQuery,
        db: InstructionDB = Depends(get_db)
):
    """Поиск инструкций"""
    try:
        return db.search_instructions(query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/similarity/")
async def calculate_similarity(
        request: SimilarityRequest,
        db: InstructionDB = Depends(get_db)
):
    """Расчет схожести между двух инструкций"""
    similarity = db.calculate_similarity(
        request.instruction_id1,
        request.instruction_id2
    )
    if similarity is None:
        raise HTTPException(status_code=404, detail="One or both instructions not found")
    return {"similarity": similarity}


@app.get("/similar/{instruction_id}", response_model=List[SearchResult])
async def find_similar_instructions(
        instruction_id: str,
        k: int = 5,
        db: InstructionDB = Depends(get_db)
):
    """Поиск инструкций, похожих на заданную"""
    results = db.find_similar_to_instruction(instruction_id, k)
    if not results:
        raise HTTPException(status_code=404, detail="Instruction not found or no similar instructions")
    return results


@app.get("/stats/", response_model=InstructionStats)
async def get_stats(db: InstructionDB = Depends(get_db)):
    """Получение статистики базы данных"""
    return db.get_statistics()


@app.post("/backup/")
async def backup_database(
        background_tasks: BackgroundTasks,
        db: InstructionDB = Depends(get_db)
):
    """Создание бэкапа базы данных"""
    import time
    timestamp = int(time.time())
    backup_file = os.path.join(db.storage_path, f"backup_{timestamp}.pkl")

    background_tasks.add_task(db.save, backup_file)
    return {"status": "backup_created", "filename": backup_file}


@app.get("/backup/stats/")
async def get_backup_stats(db: InstructionDB = Depends(get_db)):
    """Получение статистики бэкапов"""
    return db.get_backup_stats()


@app.post("/backup/cleanup/")
async def cleanup_backups(
        background_tasks: BackgroundTasks,
        db: InstructionDB = Depends(get_db)
):
    """Очистка старых бэкапов"""
    background_tasks.add_task(db._cleanup_old_backups, "autobackup")
    background_tasks.add_task(db._cleanup_old_backups, "manual")
    return {"status": "cleanup_started", "message": "Очистка бэкапов запущена в фоне"}


@app.post("/save/")
async def manual_save(
        background_tasks: BackgroundTasks,
        db: InstructionDB = Depends(get_db)
):
    """Ручное сохранение базы данных"""
    background_tasks.add_task(db.force_save)
    return {"status": "saving", "message": "База данных сохраняется в фоне"}


@app.post("/autosave/{action}")
async def control_autosave(
        action: str,  # "enable" или "disable"
        db: InstructionDB = Depends(get_db)
):
    """Управление автосохранением"""
    if action == "enable":
        db.enable_auto_save(True)
        return {"status": "autosave_enabled"}
    elif action == "disable":
        db.enable_auto_save(False)
        return {"status": "autosave_disabled"}
    else:
        raise HTTPException(status_code=400, detail="Действие должно быть 'enable' или 'disable'")


@app.get("/health/")
async def health_check():
    """Проверка здоровья сервиса"""
    try:
        # Проверяем, что модель загружена
        if EMBEDDING_MODEL is None:
            raise Exception("Embedding model not loaded")

        # Проверяем, что БД доступна
        stats = DB.get_statistics()
        backup_stats = DB.get_backup_stats()

        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "embedding_model_loaded": EMBEDDING_MODEL is not None,
            "faiss_index_size": DB.faiss_manager.index.ntotal,
            "total_instructions": stats.total_instructions,
            "auto_save_enabled": DB._auto_save_enabled,
            "changes_since_save": DB._changes_since_save,
            "last_save_time": DB._last_save_time.isoformat() if DB._last_save_time else None,
            "backups": backup_stats
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Service unhealthy: {str(e)}")


# Дополнительные утилитарные эндпоинты
@app.get("/tags/")
async def get_all_tags(db: InstructionDB = Depends(get_db)):
    """Получение всех тегов с количеством инструкций"""
    return db.tag_manager.get_tag_stats()


@app.get("/tags/{tag}/instructions")
async def get_instructions_by_tag(
        tag: str,
        db: InstructionDB = Depends(get_db)
):
    """Получение инструкций по тегу"""
    instruction_ids = db.tag_manager.search_by_tags([tag], "OR")
    instructions = [db.get_instruction(iid) for iid in instruction_ids if db.get_instruction(iid)]
    return instructions


@app.get("/tournaments/")
async def get_all_tournaments(db: InstructionDB = Depends(get_db)):
    """Получение всех турниров"""
    return list(db.indices["by_tournament"].keys())


@app.get("/tournaments/{tournament}/instructions")
async def get_instructions_by_tournament(
        tournament: str,
        db: InstructionDB = Depends(get_db)
):
    """Получение инструкций по турниру"""
    if tournament not in db.indices["by_tournament"]:
        return []

    instruction_ids = db.indices["by_tournament"][tournament]
    instructions = [db.get_instruction(iid) for iid in instruction_ids if db.get_instruction(iid)]
    return instructions


@app.get("/")
async def root():
    """Корневой эндпоинт"""
    return {
        "service": "FAISS Instruction DB Service",
        "version": "1.0.0",
        "documentation": "/docs",
        "health": "/health",
        "endpoints": [
            "/instructions/ - POST - Add instruction",
            "/search/ - POST - Search instructions",
            "/stats/ - GET - Get statistics",
            "/health/ - GET - Health check",
            "/save/ - POST - Manual save",
            "/autosave/{action} - POST - Control autosave",
            "/backup/ - POST - Create backup",
            "/backup/stats/ - GET - Backup statistics",
            "/backup/cleanup/ - POST - Cleanup old backups"
        ]
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )