from configs.settings import  settings
import managerDB
import os, json, asyncio
from utils.json_to_data import safe_llm_json_to_data
from llm_deepseek import LlmDeepseek

os.environ["DEEPSEEK_API_KEY"] = "sk-dbe2349c5e284f34b1a34e81bb6a33ac"
file_db = '/home/rag_servak/data/results/25_08_2025.db'
file_db_2 = '/home/rag_servak/data/results/22_08_2025.db'
file_summary = '/home/LLM_selfLearning/data/summary.db'

# Дооавление данных в общую таблицу
managerDB.merge_file([file_db, file_db_2], file_summary)
stat_list = managerDB.get_match(file_summary)
print(stat_list.head(1)['h_res'])

# stat_list = get_match(file_db)['stat'].iloc[0:2].to_list()# Получаем Series 1-ой строки с двумя элементами - 2 столбца
# print(stat_list)
# llm = LlmDeepseek()
# response = asyncio.run(llm.parsing(stat_list))
# print(*response, sep='\n\n')
# data = safe_llm_json_to_data(response)
# print(data)

