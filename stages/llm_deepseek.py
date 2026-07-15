import os, json, asyncio
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List, Dict, Tuple, Optional, Any


# Модели данных для API
# class Matches(BaseModel):
#     name: str
#     text: str
#     metadata: Dict[str, Any] = Field(default_factory=dict)
#     tags: List[str] = Field(default_factory=list)
#     embedding: Optional[List[float]] = None

class LlmDeepseek:

    def __init__(self):
        self.apikey = self._get_apiKey()
        self.chat = self._chat_init()

    @staticmethod
    def _get_apiKey():
        if os.getenv("DEEPSEEK_API_KEY"):
            return os.getenv("DEEPSEEK_API_KEY")
        else:
            raise ValueError("DEEPSEEK_API_KEY не найден в переменных окружения")

    def _chat_init(self):
        # Инициализация модели
        llm = ChatOpenAI(
            api_key=self.apikey,
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
            max_tokens=16384,
            temperature=0.0,
            top_p=0.95,
            seed=42,
            timeout=360,  # Увеличенный таймаут
            # Добавляем дополнительные параметры для стабильности
            request_timeout=200,
            max_retries=3
        )
        return llm

    async def parsing(self, info: str|list):
        if isinstance(info, str):
            response = await self.parse_match(info)
        elif isinstance(info, list):
            tasks = []
            [tasks.append(asyncio.create_task(self.parse_match(match)))for match in info]
            response =  await asyncio.gather(*tasks)
        return response


    async def parse_match(self, match_stat):
        system_prompt = 'Ты - профессиональный парсер текстовой информации'
        # human_prompt = '''
        # Задача: получить из текста и структурировать АБСОЛЮТНО ВСЮ информацию о матче!!!
        # Не пропусти НИЧЕГО  из данных!
        # Данные выводить не надо. Составь структуру информации с учетом контекста предматчевой статистики матча
        #
        # Предматчевая статистика матча:
        # {match_stat}
        # '''
        human_prompt = '''
        Задача: получить из текста информацию о матче:
        Дата, место, соперники, тип турнира
         последних пяти матчах укажи силу самой команды и  силу соперников(лидеры, середняки, аутсайдеры) - приведи их результат
        Ответ в формате json
        Предматчевая статистика матча: 
        {match_stat}
        '''

        # Форматируем шаблон для чат-модели
        rag_prompt = ChatPromptTemplate.from_messages(
            [("system", system_prompt),
             ("human", human_prompt)])  # ← Переменная {match_info} - не подставлена

        # Создаем цепочку: промпт → LLM
        chain = rag_prompt | self.chat
        # Получаем данные о лигах в переменную шаблона
        # Запускаем цпочку с подставлением переменной в шаблон
        response = await chain.ainvoke({
            "match_stat": match_stat
            # "question": question
        })
        try:
            if hasattr(response, 'content'):
                # Это AIMessage или подобный объект
                response_text = response.content
                print("Получен ответ от LangChain")

                # Пытаемся получить информацию о токенах
                if hasattr(response, 'response_metadata'):
                    token_usage = response.response_metadata.get('token_usage', {})
                    print(f"Token usage: {token_usage}")

            elif hasattr(response, 'choices'):
                # Это прямой ответ от OpenAI-совместимого API
                response_text = response.choices[0].message.content
                if hasattr(response, 'usage'):
                    print(f"Токены: {response.usage.completion_tokens}")

            else:
                # Неизвестный формат
                response_text = str(response)
                return response_text

        except Exception as e:
            print(f"Ошибка при обработке ответа: {e}")
            raise

        return response.content
