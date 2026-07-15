from playwright.sync_api import sync_playwright
import time, threading, json, random
from datetime import date, timedelta, datetime
import db.db as db
import db.queries as queries
import asyncio, os
from configs.settings import settings
from configs.selectors import dic_selectors
from itertools import cycle

class Loaders_Results:
    def __init__(self, file_db:str):
        self.settings = settings()
        self.base_url = settings()['results_url_base']
        self.proxy_file = self.settings['proxy_file']
        self.selectors = dic_selectors()
        self.out_db =file_db
        self.events_lst = []
        self.matches_lst = []
        self.records = [] # Промежуточная таблица с незаполненными матчами

    def get_proxy(self):
        proxy_list = []
        with open(self.proxy_file, 'r') as f:
            for line in f:
                line = line.strip()  # Убираем пробелы и \n
                if line.startswith("'") and line.endswith("'"):  # Удаляем внешние одинарные кавычки
                    line = line[1:-1]
                # Парсим строку как JSON-объект
                try:
                    proxy_data = json.loads('{' + line + '}')
                    proxy_list.append(proxy_data)
                except json.JSONDecodeError:
                    # Если есть лишние кавычки внутри, заменяем их
                    corrected_line = line.replace('"', "'")
                    proxy_data = json.loads('{' + corrected_line + '}')
                    proxy_list.append(proxy_data)
                    # Создаем циклический итератор прокси
            random.shuffle(proxy_list)
            proxy_cycle = cycle(proxy_list)
        return proxy_cycle

    def _filename_to_url(self, filename, shift=0):
        data_str = ('.').join(filename.split('/')[-1].split('.')[0].split('_'))

        date_date = datetime.strptime(data_str, '%d.%m.%Y') + timedelta(days=shift)
        data_lst =  date_date.strftime('%d.%m.%Y').split('.')
        data_lst.reverse()
        data_lst = ('-').join(data_lst)
        return data_lst

    def start(self):
        loop = asyncio.new_event_loop()
        self.records = loop.run_until_complete(self._read_empty_records())
        # print('****', self.records)
        loop.close()
        p = sync_playwright().start()

        browser = p.chromium.launch(
            proxy=next(self.get_proxy()),
            headless=True,
            args=[
                '--disable-blink-features=AutomationControlled',
                '--no-sandbox',
                '--disable-setuid-sandbox',
                '--disable-dev-shm-usage',
                '--disable-web-security',
                '--disable-features=IsolateOrigins,site-per-process',
                '--window-size=1920,1080',
                '--mute-audio',
                '--disable-infobars',
                '--disable-breakpad',
                '--disable-background-networking',
                '--disable-background-timer-throttling',
                '--disable-backgrounding-occluded-windows',
                '--disable-client-side-phishing-detection',
                '--disable-component-extensions-with-background-pages',
                '--disable-default-apps',
                '--disable-extensions',
                '--disable-hang-monitor',
                '--disable-ipc-flooding-protection',
                '--disable-popup-blocking',
                '--disable-prompt-on-repost',
                '--disable-renderer-backgrounding',
                '--disable-sync',
                '--metrics-recording-only',
                '--no-first-run',
                '--safebrowsing-disable-auto-update',
                '--enable-automation',
                '--password-store=basic',
                '--use-mock-keychain',
                '--disable-gpu'
            ],
            ignore_default_args=['--enable-automation'],
            slow_mo=100  # Добавить задержку между действиями
        )
        page = browser.new_page()
        i = 0
        while len(self.records) != 0:
            self.url = self.base_url + self._filename_to_url(self.out_db, shift=i)
            self._init_panel(page)
            i += 1
            if i == 3: break
            qry_db = [self._save_db()]
            print(f"************** {self.matches_lst}")
            thread = threading.Thread(target=self.run_async_coroutine, args=(qry_db,))
            thread.start()
            thread.join()
            self.matches_lst.clear()
        browser.close()
        p.stop()
        # os.rename(self.out_db, self.out_db.split('.')[0]+'_res.db')

    def _init_panel(self, page):
            page.goto(self.url)
            self.page = page
            self.panel = page.locator(self.selectors['results_panel'])
            search_input = page.locator("input.search-panel__input--xW3P5")
            print(len(self.records))
            copy_records = self.records.copy()
            for rec in copy_records:
                search_input.fill(f"{rec[1]} {rec[2]}")
                print(rec)
                try:
                    self.results = f'//div[contains(@class,"results-event") and contains(.,\"{rec[1]}\")'\
                              f'and contains(.,\"{rec[2]}\")]'
                    page.wait_for_selector(self.results, timeout=3000, state="visible" ) # Дождаться результатов
                    if self._clean_data(rec):
                        self.records.remove(rec)
                        print(len(self.records))
                except Exception as e:
                    print(e)
                    print(f"{rec} не найден!")
                search_input.clear()
            print(self.matches_lst)
            print(f'\nДата проверена: {self.url}\n')
            print(f'Результаты не скачаны для:\n')
            [print(rec) for rec in self.records]

    def _clean_data(self, record):
        # self.page.wait_for_selector(self.selectors['results'])
        new_events = self.panel.locator(self.results)
        for event in new_events.all():
            event_txt = event.inner_text()
            event_lst = event_txt.split('\n')
            print(event_lst)
            match_dic = {}
            if event_lst[2] == record[1] and event_lst[3] == record[2]:
                print('Полное соответствие')
                match_dic['host'] = event_lst[2]
                match_dic['guest'] = event_lst[3]
                match_dic['h_res'] = event_lst[-2]
                match_dic['g_res'] = event_lst[-1]
                self.matches_lst.append(match_dic)
                return True
            else: return False

    async def _save_db(self):
        for match in self.matches_lst:
            await db.update_res(self.out_db, 'matches', match)

    async def _read_empty_records(self):
        records = await  db.connect(queries.Queries_db.read_no_res_matches, self.out_db)
        records = list(map(lambda x: (x[0].split(' ')[0], x[1], x[2]), list(map(list, records))))
        return records

    def run_async_coroutine(self,coros):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        [loop.run_until_complete(coro) for coro in coros]
        loop.close()


filename  = '28_10_2025.db'
file_db = settings()['data_dir'] + '/' + filename
Loaders_Results(file_db=file_db).start()
