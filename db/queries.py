class Football:
    # Полный список столбцов для создания модели БД
    col_matches = {'id': 'INTEGER PRIMARY KEY AUTOINCREMENT', 'date': 'TIMESTAMP', 'league': 'TEXT', 'host': 'TEXT',
               'guest': 'TEXT', 'h_res': 'INT', 'g_res': 'INT', 'b1': 'REAL', 'bX': 'REAL', 'b2': 'REAL', 'url': 'TEXT'}
    col_HA = {'HA_win': 'INT', 'HA_draw': 'INT', 'HA_loss': 'INT', 'HA_goal_avg': 'REAL', 'HA_loss_avg': 'REAL',
              'HA_yellow': 'REAL', 'HA_red': 'REAL', 'HA_corner': 'REAL', 'HA_penalty': 'REAL', 'HA_offside': 'REAL'}
    col_GA = {'GA_win': 'INT', 'GA_draw': 'INT', 'GA_loss': 'INT', 'GA_goal_avg': 'REAL', 'GA_loss_avg': 'REAL',
              'GA_yellow': 'REAL', 'GA_red': 'REAL', 'GA_corner': 'REAL', 'GA_penalty': 'REAL', 'GA_offside': 'REAL'}
    col_HJ = {'HJ_win': 'INT', 'HJ_draw': 'INT', 'HJ_loss': 'INT', 'HJ_goal_avg': 'REAL', 'HJ_loss_avg': 'REAL',
              'HJ_yellow': 'REAL', 'HJ_red': 'REAL', 'HJ_corner': 'REAL', 'HJ_penalty': 'REAL', 'HJ_offside': 'REAL'}
    col_GJ = {'GJ_win': 'INT', 'GJ_draw': 'INT', 'GJ_loss': 'INT', 'GJ_goal_avg': 'REAL', 'GJ_loss_avg': 'REAL',
              'GJ_yellow': 'REAL', 'GJ_red': 'REAL', 'GJ_corner': 'REAL', 'GJ_penalty': 'REAL', 'GJ_offside': 'REAL'}
    col_torn = {'tourn': 'TEXT'}
    columns = {**col_matches, **col_HA, **col_GA, **col_HJ, **col_GJ, **col_torn}

    # Список столбцов для наполнения БД по отдельным запросам
    col_matches_ = {'date': 'TIMESTAMP', 'league': 'TEXT', 'host': 'TEXT',
                   'guest': 'TEXT', 'h_res': 'INT', 'g_res': 'INT', 'b1': 'REAL', 'bX': 'REAL', 'b2': 'REAL', }

    col_tourn_place = {"H_place": 'INT', "G_place": 'INT', "num_place": "INT"}
    columns_summary =  {**col_matches_, **col_HA, **col_GA, **col_HJ, **col_GJ, **col_tourn_place}

    # Сопоставление списка полей на странице предматчевой статистики со столбцами БД
    fields = {'all': {'common_inds': {0: ('HA_win', 'GA_win'), 1: ('HA_draw', 'GA_draw'), 2: ('HA_loss', 'GA_loss')},
                      'stat_inds':
                          {'Всего голов': ('HA_goal_avg', 'GA_goal_avg'), 'Пропущенные': ('HA_loss_avg', 'GA_loss_avg'),
                           'Желтые карточки': ('HA_yellow', 'GA_yellow'), 'Красные карточки': ('HA_red', 'GA_red'),
                           'Угловые': ('HA_corner', 'GA_corner'), 'Штрафные удары': ('HA_penalty', 'GA_penalty'),
                           'Офсайды': ('HA_offside', 'GA_offside')}},

              'join':{'common_inds': {0: ('HJ_win', 'GJ_win'), 1: ('HJ_draw', 'GJ_draw'), 2: ('HJ_loss', 'GJ_loss')},
                      'stat_inds':
                           {'Всего голов': ('HJ_goal_avg', 'GJ_goal_avg'), 'Пропущенные': ('HJ_loss_avg', 'GJ_loss_avg'),
                            'Желтые карточки': ('HJ_yellow', 'GJ_yellow'), 'Красные карточки': ('HJ_red', 'GJ_red'),
                            'Угловые': ('HJ_corner', 'GJ_corner'), 'Штрафные удары': ('HJ_penalty', 'GJ_penalty'),
                            'Офсайды': ('HJ_offside', 'GJ_offside')}}}



class Basketball:
    # Полный список столбцов для создания модели БД
    col_matches = {'id': 'INTEGER PRIMARY KEY AUTOINCREMENT', 'date': 'TIMESTAMP', 'league': 'TEXT', 'host': 'TEXT',
                   'guest': 'TEXT', 'h_res': 'INT', 'g_res': 'INT', 'b1': 'REAL', 'bX': 'REAL', 'b2': 'REAL',
                   'url': 'TEXT'}
    col_HA = {'HA_win': 'INT', 'HA_loss': 'INT', 'HA_goal_avg': 'REAL', 'HA_sec': 'REAL', 'HA_third': 'REAL',
              'HA_penalty_p': 'REAL', 'HA_transfers': 'REAL', 'HA_rebounds': 'REAL', 'HA_falls': 'REAL', 'HA_capture': 'REAL'}
    col_GA = {'GA_win': 'INT', 'GA_loss': 'INT', 'GA_goal_avg': 'REAL', 'GA_sec': 'REAL', 'GA_third': 'REAL',
              'GA_penalty_p': 'REAL', 'GA_transfers': 'REAL', 'GA_rebounds': 'REAL', 'GA_falls': 'REAL', 'GA_capture': 'REAL'}
    col_HJ = {'HJ_win': 'INT', 'HJ_loss': 'INT', 'HJ_goal_avg': 'REAL', 'HJ_sec': 'REAL', 'HJ_third': 'REAL',
              'HJ_penalty_p': 'REAL', 'HJ_transfers': 'REAL', 'HJ_rebounds': 'REAL', 'HJ_falls': 'REAL', 'HJ_capture': 'REAL'}
    col_GJ = {'GJ_win': 'INT', 'GJ_loss': 'INT', 'GJ_goal_avg': 'REAL', 'GJ_sec': 'REAL', 'GJ_third': 'REAL',
              'GJ_penalty_p': 'REAL', 'GJ_transfers': 'REAL', 'GJ_rebounds': 'REAL', 'GJ_falls': 'REAL', 'GJ_capture': 'REAL'}
    col_torn = {'tourn': 'TEXT'}
    columns = {**col_matches, **col_HA, **col_GA, **col_HJ, **col_GJ, **col_torn}

    # Список столбцов для наполнения БД по отдельным запросам
    col_matches_ = {'date': 'TIMESTAMP', 'league': 'TEXT', 'host': 'TEXT',
                    'guest': 'TEXT', 'h_res': 'INT', 'g_res': 'INT', 'b1': 'REAL', 'bX': 'REAL', 'b2': 'REAL', }
    col_tourn_place = {"H_place": 'INT', "G_place": 'INT', "num_place": "INT"}
    columns_summary = {**col_matches_, **col_HA, **col_GA, **col_HJ, **col_GJ, **col_tourn_place}

    # Сопоставление списка полей на странице предматчевой статистики со столбцами БД
    fields = {'all': {'common_inds': {0: ('HA_win', 'GA_win'), 1: ('HA_loss', 'GA_loss')},
                      'stat_inds':
                          {'Очки': ('HA_goal_avg', 'GA_goal_avg'), '2-очковые': ('HA_sec', 'GA_sec'),
                            '3-очковые': ('HA_third', 'GA_third'), 'Штрафные очки': ('HA_penalty_p', 'GA_penalty_p'),
                            'Передачи': ('HA_transfers', 'GA_transfers'), 'Подборы': ('HA_rebounds', 'GA_rebounds'),
                            'Фолы': ('HA_falls', 'GA_falls'), 'Перехваты': ('HA_capture', 'GA_capture')}},

              'join':{'common_inds': {0: ('HJ_win', 'GJ_win'), 1: ('HJ_loss', 'GJ_loss')},
                      'stat_inds':
                           {'Очки': ('HJ_goal_avg', 'GJ_goal_avg'), '2-очковые': ('HJ_sec', 'GJ_sec'),
                            '3-очковые': ('HJ_third', 'GJ_third'), 'Штрафные очки': ('HJ_penalty_p', 'GJ_penalty_p'),
                            'Передачи': ('HJ_transfers', 'GJ_transfers'), 'Подборы': ('HJ_rebounds', 'GJ_rebounds'),
                            'Фолы': ('HJ_falls', 'GJ_falls'), 'Перехваты': ('HJ_capture', 'GJ_capture')}}}


class Queries_db:
    read_all_matches = '''SELECT * FROM matches'''
    read_matches = '''SELECT date, host,guest FROM matches'''
    read_no_res_matches = '''SELECT date, host,guest FROM matches WHERE h_res is NULL AND g_res is NULL'''
    list_dubl_match = '''SELECT date, host, guest, COUNT(*) FROM matches GROUP BY date,host, guest HAVING COUNT(*) > 1;'''
    del_dubl_match = '''DELETE FROM matches WHERE id NOT IN (SELECT MIN(id) FROM matches GROUP BY host, guest); '''
    del_dubl_summary = '''DELETE FROM matches WHERE ROWID NOT IN (SELECT ROWID FROM matches GROUP BY date, host, guest); '''
    matches_not_fill = """SELECT * FROM matches  WHERE url != ''"""
    del_match = """ DELETE FROM matches WHERE id=:number"""