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

class FootballInstructionMemory:
    """Память инструкций с векторным поиском для релевантности"""

    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
        self.vector_store = None
        self.instructions = []
        self.instruction_metadata = []
        self._initialize_base_instructions()

    def _initialize_base_instructions(self):
        """Базовые инструкции для старта системы"""
        base_instructions = [
            "Анализируй текущую форму команд, а не исторические достижения",
            "Учитывай мотивацию команд в контексте турнирного положения",
            "Обращай внимание на сыгранность состава в начале сезона",
            "Выявляй разрыв между букмекерской оценкой и реальной силой команд",
            "Учитывай домашний фактор для разных лиг и турниров"
        ]

        for instruction in base_instructions:
            self.add_instruction(instruction, {"type": "base", "success_count": 1})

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
            "usage_count": 0,
            "success_count": metadata.get("success_count", 0)
        })

        # Перестраиваем векторное хранилище
        self._rebuild_vector_store()

    def _rebuild_vector_store(self):
        """Перестроение векторного хранилища"""
        if self.instructions:
            self.vector_store = FAISS.from_texts(
                self.instructions,
                self.embedding_model,
                metadatas=self.instruction_metadata
            )

    def find_relevant_instructions(self, query: str, k: int = 10) -> List[Tuple[str, Dict]]:
        """Поиск наиболее релевантных инструкций для конкретного матча"""
        if not self.vector_store:
            return []

        # Поиск по схожести
        docs = self.vector_store.similarity_search(query, k=k)

        # Ранжируем с учетом успешности инструкций
        scored_instructions = []
        for doc in docs:
            metadata = doc.metadata
            success_rate = metadata.get("success_count", 0) / max(metadata.get("usage_count", 1), 1)
            base_score = 1.0 - (docs.index(doc) / len(docs))  # Базовый вес по позиции
            final_score = base_score * (1 + success_rate)

            scored_instructions.append((doc.page_content, metadata, final_score))

        # Сортируем по итоговому score
        scored_instructions.sort(key=lambda x: x[2], reverse=True)

        # Обновляем счетчики использования
        for content, metadata, _ in scored_instructions:
            metadata["usage_count"] = metadata.get("usage_count", 0) + 1

        return [(content, metadata) for content, metadata, _ in scored_instructions[:k]]

    def update_instruction_success(self, instruction_id: str, success: bool):
        """Обновление статистики успешности инструкции"""
        for metadata in self.instruction_metadata:
            if metadata.get("id") == instruction_id:
                if success:
                    metadata["success_count"] = metadata.get("success_count", 0) + 1
                break

    def save(self, filepath: str):
        """Сохранение памяти в файл"""
        data = {
            "instructions": self.instructions,
            "metadata": self.instruction_metadata
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def load(self, filepath: str):
        """Загрузка памяти из файла"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.instructions = data["instructions"]
        self.instruction_metadata = data["metadata"]
        self._rebuild_vector_store()
