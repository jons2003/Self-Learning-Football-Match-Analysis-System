import os
from datetime import date, datetime
from configs.selectors import dic_selectors
def settings():

    # home_dir = f"{os.path.dirname(os.getcwd())}".replace('\\', '/')
    home_dir = f"{os.getcwd()}".replace('\\', '/')
    print(home_dir)
    configs_dir = f"{home_dir}/configs"
    data_dir = f"{home_dir}/data"
    proxy_file = f'{configs_dir}/proxy.txt'
    base_url = 'https://fon.bet'
    results_url_base = base_url+'/results?date='
    url_events = 'https://fon.bet/sports/football?dateInterval=6'
    matches_db = f"{data_dir}/{date.today().strftime('%d_%m_%Y')}.db"
    selectors = dic_selectors()
    interpreter = '/home/rag_servak/bin/python'

    return locals()

