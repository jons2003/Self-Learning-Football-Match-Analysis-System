def dic_selectors():

    matches = "//div[@class='sport-competition-wrap--x2876' or @class='sport-base-event-wrap--WmtIb' and " \
              ".//span[@class='button--_ckCX _hasText--a86Tm _interactive--hyuU0 statistics--wVRAl _hover--E7Xjw _size_s--yzKqI _theme_gray--a_u1T']]"

    match_one = "//div[@class='sport-base-event-wrap--WmtIb' and .//span[contains(@class, 'statistics--wVRAl')]]"

    panel_events = "//div[@class='scroll-area__view-port__default--J1yYl _vertical-overflow--MM_JO sport-area__grow__scrollable--NXWhy']"
    btn_config_open = "//div[@class='sport-settings-menu__button--UueSg horizontal-panel__fixed-item--LfQsd']"
    btn_config_close = "//div[@class='sport-settings-menu__button--UueSg _pressed--MR4sh horizontal-panel__fixed-item--LfQsd']"
    popup_config_panel = "//div[@class='sport-settings-menu__popup__panel--lird3']"
    checkbox_hidden_all = "//div[@class='container--JYNWG container_verticalCenter--NqLJv container_interactive--SJazU container_small--RsFaW checkbox--eFYoU']"

    all_coeffs = "//*[contains(@class,'scroll-area__view-port__default--J1yYl _vertical-overflow--MM_JO view-port--y9GU7')]"
    tables_coeffs = "//*[contains(@class,'market-group-box--fCog3')]"
    header_table =  ".text--NI31Y"
    body_table = "//*[contains(@class,'body--XZYu0 _horizontal--rd1ss')]"


    btn_stat_open = "//span[@class='hide svg-resource--QrfQ8 icon-statistics--ZCDOx']"
    table_stat = "//*[contains(@class,'fader--HSai_ _relative--UWIf7 main--CiT7S')]"
    res_last_matches = "//*[contains(@class,'legend-diagram--iW2Hn')]"
    stat_last_matches = "//*[@class='block--mdeBx root-block--R8PD9']"

    btn_join = "//span[@class='button--_ckCX _sizeS--oOR7J _hasText--a86Tm _interactive--hyuU0 item--Dka4c' and text()='Очные встречи']"
    table_join = "//*[contains(@class,'widget--osItK sport-filter-layout--f7YgJ _horizontal--kRGn4')]"
    res_join_matches = "//div[contains(@class, 'scroll-area__view-port--F1xJK')]/div/div[contains(@class, 'sport-footer__wrap--JGtZT')]/div[contains(@class, 'sport-stats-component--LGqHa')]/div[contains(@class, 'fader--HSai_')]/div[2]/div[1]/div[contains(@class, 'body--VUxz9')]/div/div/div[contains(@class, 'header--fdAEQ')]/div[contains(@class, 'row--n7aJo')]//ul"
    stat_join_matches = "//*[@class='block--mdeBx metrics-block--0Jfjx']"

    btn_tourn = "//span[@class='button--_ckCX _sizeS--oOR7J _hasText--a86Tm _interactive--hyuU0 item--Dka4c' and text()='Турнир']"
    table_tourn = "//*[contains(@class,'fader--HSai_ _relative--UWIf7 main--CiT7S')]"
    # places = "//div[contains(@class,'row--Pg6fd row--hxqXj')]"
    places = "//div[contains(@class,'row--Pg6fd')]"

    btn_commands =  "//span[@class='button--_ckCX _sizeS--oOR7J _hasText--a86Tm _interactive--hyuU0 item--Dka4c' and text()='Составы']"
    table_commands = "//*[contains(@class, 'fader--HSai_ _relative--UWIf7 main--CiT7S')]"

    results_panel =  '//*[contains(@class, "results-list")]//*[contains(@class, "virtual-list")]'


    # results = "//div[contains(@class,'results-event--Me6XJ')]"
    results = "//div[@class='results-event--Me6XJ _lastInSport--dBjFB _search-selected--NmxDo' and text()='Турнир']"




    return locals()
