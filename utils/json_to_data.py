import json, re

def safe_llm_json_to_data(text):
    # Ищем блок между ```json и ```
    match = re.search(r"```json\s*({.*?})\s*```", text, re.DOTALL)
    if match:
        return match.group(1)
    # Если нет markdown-блоков — возможно, чистый JSON
    if text.strip().startswith("{") and text.strip().endswith("}"):
        return text
    raise ValueError("Не удалось найти JSON в ответе")
