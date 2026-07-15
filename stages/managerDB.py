import os

from pandas import DataFrame, Series

from db.db import connect
import sqlite3
import  pandas as pd


def merge_file(files_list: list, file_summary: str) -> pd.DataFrame:
    """
    Добавление данных из ежедневных файлов в общий файл
    - name:  date, league, host, guest
    - stat: обзор, очные встречи, турнирное положение, составы
    - h_res, g_res: счет матча
    - stage: pretrain/aftertrain - признак данные матча не использовались/использовались в обучении
    """
    # Финальные колонки
    final_columns = ['name', 'stat', 'h_res', 'g_res', 'stage']

    # Загружаем существующие данные
    if os.path.exists(file_summary):
        conn = sqlite3.connect(file_summary)
        df_existing = pd.read_sql('SELECT * FROM matches', conn)
        conn.close()

        # Добавляем недостающие колонки
        for col in ['h_res', 'g_res']:
            if col not in df_existing.columns:
                df_existing[col] = ''
    else:
        df_existing = pd.DataFrame(columns=final_columns)

    # Загружаем новые данные
    df_new = pd.DataFrame(columns=final_columns)
    for file in files_list:
        if file != file_summary and os.path.exists(file):
            df_file = pd.read_sql('SELECT * FROM matches', sqlite3.connect(file))

            # Простая обработка - берем только нужные колонки если они есть
            file_df = pd.DataFrame()
            file_df['name'] = df_file.apply(
                lambda
                    row: f"{row.get('date', '')},{row.get('league', '')},{row.get('host', '')},{row.get('guest', '')}",
                axis=1
            )
            file_df['stat'] = df_file.apply(
                lambda
                    row: f"{row.get('view', '')}\n{row.get('joins', '')}\n{row.get('tourn', '')}\n{row.get('command', '')}\n{row.get('coeffs', '')}",
                axis=1
            )
            file_df['h_res'] = df_file.get('h_res', '')
            file_df['g_res'] = df_file.get('g_res', '')
            file_df['stage'] = 'pretrain'

            df_new = pd.concat([df_new, file_df], ignore_index=True)

    # Объединяем
    if not df_new.empty:
        df_new = df_new.drop_duplicates(subset=['name'], keep='first')

    if df_existing.empty:
        df_result = df_new
    elif df_new.empty:
        df_result = df_existing
    else:
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_result = df_combined.drop_duplicates(subset=['name'], keep='first')

    # Сохраняем
    conn = sqlite3.connect(file_summary)
    df_result.to_sql('matches', conn, if_exists='replace', index=False)
    conn.close()

    return df_result



def get_match(file_summary:str) -> pd.DataFrame:
    pass
    '''
    Возвращает упакованный Series всех матчей из файла
    в столбцах списки текстовых данных о матче:
            - name: идентификатор матча - [дата, лига, хозяева, гости]
            - stat: предматчевая статистика - [общая статистика, очные встречи, турнирная таблица, составы, кэфы букмекера] 
    '''
    conn = sqlite3.connect(file_summary)
    df = pd.read_sql('''SELECT * FROM matches''', conn)
    conn.close()
    return df


