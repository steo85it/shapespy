import numpy as np

def et_from_getImageTime(img_time_since_first, js):
    cet  = float(js["m_centerEphemerisTime"])
    t0   = float(js["m_intTimeStartTimes"][0])
    Lref = float(js["m_intTimeLines"][0])   # often 0.5
    dt   = float(js["m_intTimes"][0])
    et_first = cet + t0 + (0.5 - Lref)*dt
    return et_first + float(img_time_since_first)

def sun_nearest_at(et_abs, js):
    cet  = float(js["m_centerEphemerisTime"])
    t0E  = float(js["m_t0Ephem"])
    dtE  = float(js["m_dtEphem"])
    et0  = cet + t0E
    N    = len(js["m_sunPosition"]) // 3
    idx  = int(round((et_abs - et0)/dtE))
    idx  = max(0, min(N-1, idx))
    off  = 3*idx
    return np.array(js["m_sunPosition"][off:off+3], float), idx
