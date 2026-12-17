def formasyon_bul(df):
    fiyatlar = df["Close"].values
    yuksekler = df["High"].values
    dusukler = df["Low"].values
    n = len(df)
    son_fiyat = fiyatlar[-1]

    tepe_idx = argrelextrema(yuksekler, np.greater, order=5)[0]
    dip_idx = argrelextrema(dusukler, np.less, order=5)[0]

    if len(tepe_idx) < 3 or len(dip_idx) < 3:
        return None

    t1, t2, t3 = yuksekler[tepe_idx[-3]], yuksekler[tepe_idx[-2]], yuksekler[tepe_idx[-1]]
    d1, d2, d3 = dusukler[dip_idx[-3]], dusukler[dip_idx[-2]], dusukler[dip_idx[-1]]

    def hedef_stop_temiz(bas_idx, hedef, stop, yukari=True):
        """Son kırılım/dönüş noktasından bugüne hedefe veya stopa değmemiş olmalı."""
        if bas_idx >= n - 1:
            return True
        aralik_h = yuksekler[bas_idx:]
        aralik_l = dusukler[bas_idx:]
        if yukari:
            return np.max(aralik_h) < hedef and np.min(aralik_l) > stop
        else:
            return np.min(aralik_l) > hedef and np.max(aralik_h) < stop

    # 1. ÇİFT DİP (ERKEN UYARI)
    if abs(d2 - d3) / d2 < 0.015 and dip_idx[-1] > dip_idx[-2] and dip_idx[-1] >= n - 10:
        aradaki_tepeler = [yuksekler[i] for i in tepe_idx if dip_idx[-2] < i < dip_idx[-1]]
        boyun = max(aradaki_tepeler) if aradaki_tepeler else t3
        dip_min = min(d2, d3)
        hedef = boyun + (boyun - dip_min)
        stop = dip_min * 0.985
        if boyun > dip_min and dip_min <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [[(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
                return ("ÇİFT DİP (Erken)", boyun, hedef, stop, cizgiler)

    # 2. ÇİFT TEPE (ERKEN UYARI)
    if abs(t2 - t3) / t2 < 0.015 and tepe_idx[-1] > tepe_idx[-2] and tepe_idx[-1] >= n - 10:
        aradaki_dipler = [dusukler[i] for i in dip_idx if tepe_idx[-2] < i < tepe_idx[-1]]
        boyun = min(aradaki_dipler) if aradaki_dipler else d3
        tepe_max = max(t2, t3)
        hedef = boyun - (tepe_max - boyun)
        stop = tepe_max * 1.015
        if boyun < tepe_max and boyun * 0.995 <= son_fiyat <= tepe_max:
            if hedef_stop_temiz(tepe_idx[-1], hedef, stop, yukari=False):
                cizgiler = [[(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
                return ("ÇİFT TEPE (Erken)", boyun, hedef, stop, cizgiler)

    # 3. TOBO (ERKEN UYARI)
    if d2 < d1 and d2 < d3 and abs(d1 - d3) / d1 < 0.025 and dip_idx[-1] >= n - 10:
        boyun = max(t2, t3)
        hedef = boyun + (boyun - d2)
        stop = d3 * 0.985
        if boyun > d2 and d3 <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [[(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]]
                return ("TOBO (Sağ Omuz - Erken)", boyun, hedef, stop, cizgiler)

    # 4. OBO (ERKEN UYARI)
    if t2 > t1 and t2 > t3 and abs(t1 - t3) / t1 < 0.025 and tepe_idx[-1] >= n - 10:
        boyun = min(d2, d3)
        hedef = boyun - (t2 - boyun)
        stop = t3 * 1.015
        if boyun < t2 and boyun * 0.995 <= son_fiyat <= t3:
            if hedef_stop_temiz(tepe_idx[-1], hedef, stop, yukari=False):
                cizgiler = [[(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)]]
                return ("OBO (Sağ Omuz - Erken)", boyun, hedef, stop, cizgiler)

    # 5. YÜKSELEN ÜÇGEN (ERKEN UYARI)
    if abs(t2 - t3) / t2 < 0.012 and d1 < d2 < d3 and dip_idx[-1] >= n - 10:
        boyun = max(t2, t3)
        hedef = boyun + (boyun - d1)
        stop = d3 * 0.985
        if boyun > d1 and d3 <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [
                    [(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)],
                    [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
                ]
                return ("YÜKSELEN ÜÇGEN (Erken)", boyun, hedef, stop, cizgiler)

    # 6. ALÇALAN ÜÇGEN (ERKEN UYARI)
    if abs(d2 - d3) / d2 < 0.012 and t1 > t2 > t3 and tepe_idx[-1] >= n - 10:
        boyun = min(d2, d3)
        hedef = boyun - (t1 - boyun)
        stop = t3 * 1.015
        if boyun < t1 and boyun * 0.995 <= son_fiyat <= t3:
            if hedef_stop_temiz(tepe_idx[-1], hedef, stop, yukari=False):
                cizgiler = [
                    [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                    [(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]
                ]
                return ("ALÇALAN ÜÇGEN (Erken)", boyun, hedef, stop, cizgiler)

    # 7. ALÇALAN TAKOZ (ERKEN UYARI)
    if t1 > t2 > t3 and d1 > d2 > d3 and dip_idx[-1] >= n - 10:
        tepe_egim = (t3 - t1) / (tepe_idx[-1] - tepe_idx[-3])
        dip_egim = (d3 - d1) / (dip_idx[-1] - dip_idx[-3])
        if tepe_egim < dip_egim and t1 > t3:
            boyun = t3
            hedef = t1
            stop = d3 * 0.985
            if d3 <= son_fiyat <= boyun * 1.005:
                if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                    cizgiler = [
                        [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                        [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
                    ]
                    return ("ALÇALAN TAKOZ (Erken)", boyun, hedef, stop, cizgiler)

    # 8. YÜKSELEN TAKOZ (ERKEN UYARI)
    if t1 < t2 < t3 and d1 < d2 < d3 and tepe_idx[-1] >= n - 10:
        tepe_egim = (t3 - t1) / (tepe_idx[-1] - tepe_idx[-3])
        dip_egim = (d3 - d1) / (dip_idx[-1] - dip_idx[-3])
        if dip_egim > tepe_egim and d1 < d3:
            boyun = d3
            hedef = d1
            stop = t3 * 1.015
            if boyun * 0.995 <= son_fiyat <= t3:
                if hedef_stop_temiz(tepe_idx[-1], hedef, stop, yukari=False):
                    cizgiler = [
                        [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                        [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
                    ]
                    return ("YÜKSELEN TAKOZ (Erken)", boyun, hedef, stop, cizgiler)

    # 9. SİMETRİK ÜÇGEN (ERKEN UYARI)
    if t1 > t2 > t3 and d1 < d2 < d3 and (tepe_idx[-1] >= n - 10 or dip_idx[-1] >= n - 10):
        yukari = son_fiyat >= (t3 + d3) / 2
        boyun = t3 if yukari else d3
        yukseklik = t1 - d1
        hedef = boyun + yukseklik if yukari else boyun - yukseklik
        stop = d3 * 0.985 if yukari else t3 * 1.015
        bas_idx = dip_idx[-1] if yukari else tepe_idx[-1]
        if (yukari and d3 <= son_fiyat <= boyun * 1.005) or (not yukari and boyun * 0.995 <= son_fiyat <= t3):
            if hedef_stop_temiz(bas_idx, hedef, stop, yukari=yukari):
                cizgiler = [
                    [(df.index[tepe_idx[-3]], t1), (df.index[tepe_idx[-1]], t3)],
                    [(df.index[dip_idx[-3]], d1), (df.index[dip_idx[-1]], d3)]
                ]
                return ("SİMETRİK ÜÇGEN (Erken)", boyun, hedef, stop, cizgiler)

    # 10. FİNCAN KULP (ERKEN UYARI)
    if abs(t1 - t2) / t1 < 0.02 and d2 < d1 and d2 < d3 and d3 > d2 + (t2 - d2) * 0.5 and dip_idx[-1] >= n - 10:
        boyun = max(t1, t2)
        hedef = boyun + (boyun - d2)
        stop = d3 * 0.985
        if boyun > d2 and d3 <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [
                    [(df.index[tepe_idx[-3]], t1), (df.index[dip_idx[-2]], d2), (df.index[tepe_idx[-2]], t2)],
                    [(df.index[tepe_idx[-2]], t2), (df.index[dip_idx[-1]], d3), (df.index[-1], boyun)]
                ]
                return ("FİNCAN KULP (Erken)", boyun, hedef, stop, cizgiler)

    # 11. BOĞA BAYRAĞI (ERKEN UYARI)
    direk_bas = np.min(dusukler[-45:-20])
    direk_tepe = np.max(yuksekler[-25:-10])
    if (direk_tepe - direk_bas) / direk_bas > 0.12 and t2 > t3 and d2 > d3 and d3 > direk_bas + (direk_tepe - direk_bas) * 0.5 and dip_idx[-1] >= n - 10:
        boyun = t3
        hedef = boyun + (direk_tepe - direk_bas)
        stop = d3 * 0.985
        if d3 <= son_fiyat <= boyun * 1.005:
            if hedef_stop_temiz(dip_idx[-1], hedef, stop, yukari=True):
                cizgiler = [
                    [(df.index[-40], direk_bas), (df.index[tepe_idx[-2]], direk_tepe)],
                    [(df.index[tepe_idx[-2]], t2), (df.index[tepe_idx[-1]], t3)],
                    [(df.index[dip_idx[-2]], d2), (df.index[dip_idx[-1]], d3)]
                ]
                return ("BOĞA BAYRAĞI (Erken)", boyun, hedef, stop, cizgiler)

    return None
