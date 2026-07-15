# client/faiss_client.py
import requests
import json
from typing import List, Dict, Optional
from datetime import datetime


class FAISSDBClient:
    """Клиент для работы с FAISS микросервисом"""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url

    def add_instruction(self, text: str, metadata: Dict = None, tags: List[str] = None) -> Dict:
        """Добавление инструкции"""
        payload = {
            "text": text,
            "metadata": metadata or {},
            "tags": tags or []
        }

        response = requests.post(
            f"{self.base_url}/instructions/",
            json=payload
        )
        response.raise_for_status()
        return response.json()

    def batch_add_instructions(self, instructions: List[Dict]) -> List[Dict]:
        """Пакетное добавление инструкций"""
        payload = {"instructions": instructions}

        response = requests.post(
            f"{self.base_url}/instructions/batch/",
            json=payload
        )
        response.raise_for_status()
        return response.json()

    def search_instructions(
            self,
            query_text: str,
            k: int = 10,
            filters: Optional[Dict] = None,
            use_semantic: bool = True,
            use_tags: bool = False,
            tag_filter: Optional[List[str]] = None
    ) -> List[Dict]:
        """Поиск инструкций"""
        payload = {
            "query_text": query_text,
            "k": k,
            "filters": filters,
            "use_semantic": use_semantic,
            "use_tags": use_tags,
            "tag_filter": tag_filter
        }

        response = requests.post(
            f"{self.base_url}/search/",
            json=payload
        )
        response.raise_for_status()
        return response.json()

    def get_instruction(self, instruction_id: str) -> Dict:
        """Получение инструкции по ID"""
        response = requests.get(f"{self.base_url}/instructions/{instruction_id}")
        response.raise_for_status()
        return response.json()

    def find_similar_instructions(self, instruction_id: str, k: int = 5) -> List[Dict]:
        """Поиск похожих инструкций"""
        response = requests.get(f"{self.base_url}/similar/{instruction_id}?k={k}")
        response.raise_for_status()
        return response.json()

    def get_statistics(self) -> Dict:
        """Получение статистики"""
        response = requests.get(f"{self.base_url}/stats/")
        response.raise_for_status()
        return response.json()

    def get_instructions_by_tag(self, tag: str) -> List[Dict]:
        """Получение инструкций по тегу"""
        response = requests.get(f"{self.base_url}/tags/{tag}/instructions")
        response.raise_for_status()
        return response.json()

    def get_instructions_by_tournament(self, tournament: str) -> List[Dict]:
        """Получение инструкций по турниру"""
        response = requests.get(f"{self.base_url}/tournaments/{tournament}/instructions")
        response.raise_for_status()
        return response.json()

    def health_check(self) -> Dict:
        """Проверка здоровья сервиса"""
        response = requests.get(f"{self.base_url}/health/")
        response.raise_for_status()
        return response.json()


# Пример использования
def example_usage():
    """Пример использования клиента"""

    client = FAISSDBClient()

    # Проверка здоровья
    health = client.health_check()
    print(f"Service health: {health}")

    # Добавление инструкций
    # instruction1 = client.add_instruction(
    #     text="В начале сезона в Серии B при равных показателях команд учитывай высокую вероятность ничьи",
    #     metadata={
    #         "tournament": "Серия B",
    #         "season_stage": "начало сезона",
    #         "type": "learned"
    #     },
    #     tags=["Серия_B", "начало_сезона", "ничья", "равные_команды"]
    # )
    instruction1 = client.add_instruction(
        text=" 32-ой туре сезона из 35 считаем  концом сезона",
        metadata={
            "tournament": "Серия B",
            "season_stage": "начало сезона",
            "type": "learned"
        },
        tags=["Серия_B", "начало_сезона", "ничья", "равные_команды"]
    )
    print(f"Added instruction: {instruction1['id']}")

    # Поиск инструкций
    # results = client.search_instructions(
    #     query_text="Что делать при равных командах в начале сезона?",
    #     k=5,
    #     tag_filter=["ничья", "начало_сезона"]
    # )
    results = client.search_instructions(
        query_text="10-ый тур это какой период сезона?",
        k=5,
        tag_filter=["ничья", "конец_сезона"]
    )

    print(f"Found {len(results)} instructions")
    for result in results:
        print(f"- {result['instruction']['text']}... (score: {result['combined_score']:.2f})")

    # Получение статистики
    stats = client.get_statistics()
    print(f"Total instructions: {stats['total_instructions']}")
    print(f"Top tags: {stats['top_tags']}")


if __name__ == "__main__":
    example_usage()