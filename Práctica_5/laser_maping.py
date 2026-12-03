import HAL
import WebGUI
import Frequency
import math
import numpy as np
from collections import deque

# PARÁMETROS 
# 1: getOdom | 2: getOdom2 | 3: getOdom3
ODOM_VERSION = 1

# Mapa probabilístico 
H = 970                          # alto del mapa (píxeles)
W = 1500                         # ancho del mapa (píxeles)
P_OCUPADA = 0.7                  # probabilidad de ocupado en el modelo axial
P_LIBRE = 0.4                    # probabilidad de libre en el modelo axial
L_MIN = math.log(0.03)           # saturación inferior de log-odds (rho = 0.03)
L_MAX = math.log(30.0)           # saturación superior de log-odds (rho = 30)
OCC_OFFS = (0.0, 1.0)            # píxeles ocupados: impacto y el siguiente (grosor)
FREE_MARGIN_PIX = 2.0            # el rayo deja de marcar libre 2 px antes del impacto
MIN_DIST = 0.10                  # m: movimiento mínimo para integrar un barrido
MIN_GIRO = 0.10                  # rad: giro mínimo para integrar un barrido
W_MAP_MAX = 0.30                 # rad/s: no se integra si el robot gira más rápido

# Mapa grueso 
K = 4                            # píxeles por bloque
GH = H // K                      # alto del mapa grueso (bloques)
GW = W // K                      # ancho del mapa grueso (bloques)
TH_OCC = 1.0                     # log-odds para clasificar bloque ocupado
TH_FREE = -0.3                   # log-odds para clasificar bloque libre
INFLA = 6                        # margen de seguridad en bloques 
INFLA_MIN = 4                    # margen de respaldo en bloques 

# Exploración 
PARED_MIN_M = 6.0                # m: extensión mínima para considerar pared
PARED_P = 3                      # factor de reducción del mapa para detectar paredes
R_MAX = 14                       # bloques: banda de exploración pegada a paredes 
BOLSA_RAD = 1                    # radio para eliminar zonas sin ver finas 
BOLSA_GEN = 3                    # radio para eliminar zonas sin ver en EXPLORAR 
FRONT_MARGIN = 3                 # bloques: margen frontal para zona sin ver 
VISTA = 10                       # bloques: distancia para mirar una zona sin ver 
PESO_GIRO = 12.0                 # coste (bloques) por radián de giro al elegir destino
MIN_CARRIL = 4                   # recorrido recto mínimo (bloques) al buscar pared
LOOK = 7                         # bloques de anticipación sobre el camino

# Control y seguridad 
X0 = 0.32                        # m: semilargo del corredor frontal del robot
ANCHO = 0.38                     # m: semiancho del corredor frontal del robot
D_STOP = 0.5                     # m: distancia frontal para escapar
D_SLOW = 1.2                     # m: distancia frontal para empezar a frenar
V_MAX = 1.1                      # m/s: velocidad máxima
V_MIN_FRAC = 0.3                 # fracción mínima de velocidad al frenar
W_CURVA = 0.30                   # rad/s: corrección avanzando
W_TURN_MAX = 1.5                 # rad/s: giro parado máximo
GIRO_ON = 0.6                    # rad: error para empezar a girar parado
GIRO_OFF = 0.15                  # rad: error para dejar de girar parado

# Escape, huida y atasco 
ESC_BACK = 10                    # iteraciones de marcha atrás en escape
ESC_TURN_MAX = 30                # iteraciones de giro máximo en escape
D_LIBRE_ESC = 1.0                # m: frente libre para terminar el escape
D_ATRAS = 0.40                   # m: hueco detrás para retroceder
RACHA_ESC = 3                    # escapes en VENTANA_ESC para activar huida
VENTANA_ESC = 150                # iteraciones: ventana para contar escapes (15 s)
HUIDA_IT = 20                    # iteraciones avanzando recto tras una racha
T_ATASCO = 80                    # iteraciones para detectar atasco (8 s)
D_ATASCO = 0.35                  # m: recorrido mínimo en T_ATASCO para no atascarse
IT_META_MAX = 250                # iteraciones máximas para llegar a una meta (25 s)

# Constantes derivadas 
L_OCC = math.log(P_OCUPADA / (1 - P_OCUPADA))    # log(rho_obs) - log(rho_apriori)
L_FREE = math.log(P_LIBRE / (1 - P_LIBRE))       # log(rho_free) - log(rho_apriori)
log_odds = np.zeros((H, W), dtype=np.float32)    # 0 = desconocido (p = 0.5)
LUT = (255.0 / (1.0 + np.exp(np.linspace(L_MIN, L_MAX, 256)))).astype(np.uint8)   # log-odds -> gris
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
OFFSET = 0.0                     # ángulo del frente del láser (se calibra al arrancar)
MIRROR = 1                       # sentido de giro del láser (se calibra al arrancar)


# Utilidades
def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def leer_odom():
    if ODOM_VERSION == 2:
        return HAL.getOdom2()
    if ODOM_VERSION == 3:
        return HAL.getOdom3()
    return HAL.getOdom()


def calibrar_mapa():
    """[col, fila] = origen + A @ [x, y]. poseToMap se llama solo 3 veces."""
    D = 20.0
    x0, y0, _ = WebGUI.poseToMap(0.0, 0.0, 0.0)
    xx, xy, _ = WebGUI.poseToMap(D, 0.0, 0.0)
    yx, yy, _ = WebGUI.poseToMap(0.0, D, 0.0)
    A = np.array([[(xx - x0) / D, (yx - x0) / D],
                  [(xy - y0) / D, (yy - y0) / D]], dtype=float)
    return np.array([x0, y0], dtype=float), A


def a_mundo(r, c):
    """Centro del bloque (fila, columna) en coordenadas del mundo (m)."""
    w = A_inv @ (np.array([c * K + K / 2.0, r * K + K / 2.0]) - origen)
    return float(w[0]), float(w[1])


def bloque_robot(odom):
    p = origen + A @ np.array([odom.x, odom.y])
    return (int(min(max(p[1] // K, 0), GH - 1)), int(min(max(p[0] // K, 0), GW - 1)))


def indices(cols, filas):
    """Índices lineales de las celdas (col, fila) que caen dentro del mapa."""
    ok = (cols >= 0) & (cols < W) & (filas >= 0) & (filas < H)
    return filas[ok] * W + cols[ok]


def angulos(laser):
    """Ángulo de cada rayo respecto al frente del robot (positivo = antihorario)."""
    n = len(laser.values)
    return MIRROR * (laser.minAngle + np.arange(n) * (laser.maxAngle - laser.minAngle) / n - OFFSET)


# Calibración del láser 
def nube(m, laser, off, mir):
    """Puntos de impacto de un barrido en el mundo (m) suponiendo frente=off y sentido=mir."""
    x, y, yaw, r = m
    a = laser.minAngle + np.arange(len(r)) * (laser.maxAngle - laser.minAngle) / len(r)
    ok = np.isfinite(r) & (r > laser.minRange) & (r < laser.maxRange - 0.10)
    g = yaw + mir * (a[ok] - off)
    return np.column_stack((x + r[ok] * np.cos(g), y + r[ok] * np.sin(g)))


def consistencia(p, q):
    """Fracción de puntos de q con un punto de p a menos de 15 cm."""
    if len(p) < 10 or len(q) < 10:
        return 0.0
    d = np.min(np.linalg.norm(q[:, None, :] - p[None, :, :], axis=2), axis=1)
    return float(np.mean(d < 0.15))


def calibrar_laser(muestras, laser):
    """Con 3 barridos (inicio, tras avanzar, tras girar) prueba las 8 combinaciones (frente a 0/90/180/270
    grados, sentido normal/espejo) y elige la que hace coincidir los mismos obstáculos desde las 3 poses."""
    combos = [(off, mir) for off in (0.0, math.pi / 2, math.pi, -math.pi / 2) for mir in (1, -1)]

    def puntos(c):
        n = [nube(m, laser, *c) for m in muestras]
        return sum(consistencia(n[i], n[j]) for i in range(3) for j in range(3) if i != j)

    p = [puntos(c) for c in combos]
    i = int(np.argmax(p))
    return combos[i] if p[i] >= 0.5 else (math.pi / 2, 1)     # sin información fiable: valor por defecto


# Mapa probabilístico
def actualizar_mapa(laser, odom):
    """Integra un barrido con la regla de Bayes (suma de log-odds) y satura.
    Modelo axial: libre hasta FREE_MARGIN_PIX antes del impacto; ocupado en el impacto y OCC_OFFS más allá."""
    r = np.array(laser.values, dtype=float)
    ang = angulos(laser)
    r = np.where(np.isfinite(r), r, laser.maxRange)           # sin impacto -> rango máximo
    ok = r > laser.minRange
    r, ang = r[ok], ang[ok]
    hit = r < laser.maxRange - 0.10                           # el rayo terminó en un obstáculo

    d_pix = A @ np.vstack((np.cos(odom.yaw + ang), np.sin(odom.yaw + ang)))
    escala = np.linalg.norm(d_pix, axis=0)                    # píxeles por metro en cada rayo
    u = d_pix / escala                                        # dirección unitaria en píxeles
    r_pix = r * escala
    p0 = origen + A @ np.array([odom.x, odom.y])              # robot en píxeles

    # Ocupadas: el impacto y los píxeles siguientes
    ocupadas = np.unique(np.concatenate([
        indices(np.round(p0[0] + (r_pix[hit] + k) * u[0][hit]).astype(int),
                np.round(p0[1] + (r_pix[hit] + k) * u[1][hit]).astype(int)) for k in OCC_OFFS]))

    # Libres: todo el rayo hasta FREE_MARGIN_PIX antes del impacto
    t = np.arange(0, int(laser.maxRange * np.linalg.norm(A, axis=0).max()) + 3)[None, :]
    mask = t < (r_pix[:, None] - FREE_MARGIN_PIX)
    c = np.round(p0[0] + t * u[0][:, None]).astype(int)
    f = np.round(p0[1] + t * u[1][:, None]).astype(int)
    libres = np.setdiff1d(np.unique(indices(c[mask], f[mask])), ocupadas)

    lo = log_odds.reshape(-1)                                 # vista del mismo array
    lo[libres] += L_FREE
    lo[ocupadas] += L_OCC
    np.clip(log_odds, L_MIN, L_MAX, out=log_odds)             # saturación


def a_imagen():
    """negro = ocupado, blanco = libre, gris = desconocido."""
    idx = np.rint((log_odds - L_MIN) * (255.0 / (L_MAX - L_MIN))).astype(np.uint8)
    return LUT[idx]


# Mapa grueso y caminos
def vecinos4(m):
    r = np.zeros_like(m)
    r[1:, :] |= m[:-1, :]
    r[:-1, :] |= m[1:, :]
    r[:, 1:] |= m[:, :-1]
    r[:, :-1] |= m[:, 1:]
    return r


def dilatar(m, rad):
    """Dilatación cuadrada de radio 'rad' bloques (dos pasadas: filas y columnas)."""
    a = m.copy()
    for d in range(1, rad + 1):
        a[d:, :] |= m[:-d, :]
        a[:-d, :] |= m[d:, :]
    out = a.copy()
    for d in range(1, rad + 1):
        out[:, d:] |= a[:, :-d]
        out[:, :-d] |= a[:, d:]
    return out


def sin_bolsas(desc, rad):
    """Elimina las zonas sin ver más finas que ~2*rad bloques."""
    return dilatar(~dilatar(~desc, rad), rad)


def paredes_grandes(ocupada):
    """Bloques ocupados de conjuntos conectados con extensión >= PARED_MIN_M (las paredes).
    Los conjuntos pequeños (estanterías) no cuentan como pared, aunque siguen siendo obstáculos."""
    P = PARED_P
    h, w = GH // P, GW // P
    g = ocupada[:h * P, :w * P].reshape(h, P, w, P).any(axis=(1, 3))     # mapa reducido
    visto = np.zeros_like(g)
    grande = np.zeros_like(g)
    for r0, c0 in np.argwhere(g):
        if visto[r0, c0]:
            continue
        pila, comp = [(r0, c0)], []
        visto[r0, c0] = True
        while pila:                                                     # componente conexa (8 vecinos)
            r, c = pila.pop()
            comp.append((r, c))
            for rr in range(r - 1, r + 2):
                for cc in range(c - 1, c + 2):
                    if 0 <= rr < h and 0 <= cc < w and g[rr, cc] and not visto[rr, cc]:
                        visto[rr, cc] = True
                        pila.append((rr, cc))
        a = np.array(comp)
        if (a.max(axis=0) - a.min(axis=0)).max() + 1 >= PARED_MIN_C:
            grande[a[:, 0], a[:, 1]] = True
    pared = np.zeros((GH, GW), dtype=bool)
    pared[:h * P, :w * P] = np.repeat(np.repeat(grande, P, axis=0), P, axis=1)
    return pared & ocupada


def mapa_grueso(odom, infla):
    """Devuelve trans (libre y con margen), desc (zona sin ver), posición del robot, paredes, ocupada, libre."""
    b = log_odds[:GH * K, :GW * K].reshape(GH, K, GW, K)
    ocupada = b.max(axis=(1, 3)) > TH_OCC
    libre = ((b < TH_FREE).sum(axis=(1, 3)) > (K * K) // 2) & ~ocupada
    desc = ~ocupada & ~libre
    if BOLSA_RAD > 0:
        desc = sin_bolsas(desc, BOLSA_RAD)
    br, bc = bloque_robot(odom)

    # Margen adaptativo: el robot nunca puede acercarse a un obstáculo más de lo que ya está
    r0, c0 = max(br - infla, 0), max(bc - infla, 0)
    rs, cs = np.nonzero(ocupada[r0:br + infla + 1, c0:bc + infla + 1])
    d_r = int(np.abs([rs + r0 - br, cs + c0 - bc]).max(axis=0).min()) if rs.size else infla + 1
    trans = libre & ~dilatar(ocupada, min(infla, max(d_r - 1, 0)))
    trans[br, bc] = True
    return trans, desc, (br, bc), paredes_grandes(ocupada), ocupada, libre


def objetivos(trans, desc, ocupada, libre, negra):
    """Celdas transitables desde las que se puede mirar una zona sin explorar (a <= VISTA bloques de una
    celda libre, a >= FRONT_MARGIN de cualquier obstáculo, pegada a zona sin ver)."""
    borde = libre & ~dilatar(ocupada, FRONT_MARGIN) & vecinos4(desc) & ~negra
    return trans & dilatar(borde, VISTA)


def campo_dist(trans, inicio):
    """BFS de 4 vecinos sobre las celdas True de trans: distancia en bloques desde 'inicio' (-1 = inalcanzable)."""
    w2 = GW + 2
    tr = np.pad(trans, 1).ravel().tolist()                    # el borde False evita comprobar límites
    dist = [-1] * len(tr)
    s = (inicio[0] + 1) * w2 + inicio[1] + 1
    dist[s] = 0
    cola = deque([s])
    saltos = (-w2, w2, -1, 1)
    while cola:
        u = cola.popleft()
        d = dist[u] + 1
        for o in saltos:
            v = u + o
            if tr[v] and dist[v] < 0:
                dist[v] = d
                cola.append(v)
    return np.array(dist, dtype=np.int32).reshape(GH + 2, w2)[1:-1, 1:-1]


def camino_hasta(dist, meta):
    """Camino desde el inicio del BFS hasta 'meta', descendiendo por el campo de distancias."""
    camino = [meta]
    r, c = meta
    while dist[r, c] > 0:
        for dr, dc in DIRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < GH and 0 <= cc < GW and dist[rr, cc] == dist[r, c] - 1:
                r, c = rr, cc
                break
        else:
            break
        camino.append((r, c))
    camino.reverse()
    return camino


def destino(dist, mask, meta, odom, modo):
    """Mejor celda alcanzable de 'mask': coste = distancia + PESO_GIRO * giro necesario (prefiere seguir
    hacia delante antes que dar la vuelta). Mantiene la meta anterior si sigue siendo válida.
    Devuelve (camino, meta, modo, None) o None si no hay ninguna."""
    ok = mask & (dist >= 0)
    if not ok.any():
        return None
    if meta is not None and ok[meta]:
        dest = meta
    else:
        rs, cs = np.nonzero(ok)
        mundo = A_inv @ (np.vstack((cs * K + K / 2.0, rs * K + K / 2.0)) - origen[:, None])
        ang = np.arctan2(mundo[1] - odom.y, mundo[0] - odom.x)
        dang = np.abs(np.arctan2(np.sin(ang - odom.yaw), np.cos(ang - odom.yaw)))
        i = int(np.argmin(dist[rs, cs] + PESO_GIRO * dang))
        dest = (int(rs[i]), int(cs[i]))
    return camino_hasta(dist, dest), dest, modo, None


# Exploración pegada a las paredes
def tramo_libre(mask, pos, d, evitar=None):
    """Bloques consecutivos de 'mask' desde pos en la dirección d (opcional: parar en lo ya visitado)."""
    n, r, c = 0, pos[0], pos[1]
    while True:
        r, c = r + d[0], c + d[1]
        if not (0 <= r < GH and 0 <= c < GW and mask[r, c]):
            return n
        if evitar is not None and n >= 2 and evitar[r, c]:
            return n
        n += 1


def elegir_direccion(trans, pos, visitado):
    """Dirección con el mayor recorrido recto libre, prefiriendo zonas aún no visitadas."""
    d = max(DIRS, key=lambda x: tramo_libre(trans, pos, x, visitado))
    if tramo_libre(trans, pos, d, visitado) < MIN_CARRIL:
        d = max(DIRS, key=lambda x: tramo_libre(trans, pos, x))
    return d


def planificar(odom, meta, dir_, visitado, negra, infla):
    """Devuelve (camino, meta, modo, dir_).
    PARED:    destino preferido dentro de la banda pegada a las paredes grandes.
    EXPLORAR: no quedan zonas sin ver junto a las paredes conocidas, pero sí zonas abiertas (otra sala).
    BUSCAR:   aún no se ve ninguna pared grande; avanza recto por el tramo libre más largo.
    FIN:      no quedan zonas alcanzables por explorar."""
    trans, desc, pos, pared, ocupada, libre = mapa_grueso(odom, infla)

    if pared.any():
        zona = trans & dilatar(pared, R_MAX)                  # libre, con margen, a <= R_MAX de una pared
        zona[pos] = True
        objetivo = objetivos(trans, desc, ocupada, libre, negra)
        res = destino(campo_dist(zona, pos), objetivo & zona, meta, odom, "PARED")    # sin salir de la banda
        if res:
            return res
        dt = campo_dist(trans, pos)                           # banda cortada o robot fuera de ella
        res = destino(dt, objetivo, meta, odom, "PARED")
        if res:
            return res
        obj_gen = objetivos(trans, sin_bolsas(desc, BOLSA_GEN), ocupada, libre, negra)
        return destino(dt, obj_gen, meta, odom, "EXPLORAR") or (None, None, "FIN", None)

    dt = campo_dist(trans, pos)
    if dir_ is None:
        dir_ = elegir_direccion(trans, pos, visitado)
    n = tramo_libre(trans, pos, dir_)
    if n >= MIN_CARRIL:
        m = (pos[0] + dir_[0] * n, pos[1] + dir_[1] * n)
        if dt[m] >= 0:
            return camino_hasta(dt, m), m, "BUSCAR", dir_
    return (destino(dt, objetivos(trans, desc, ocupada, libre, negra), None, odom, "BUSCAR")
            or (None, None, "FIN", dir_))


def planificar_robusto(odom, meta, dir_, visitado, negra):
    """Con el margen normal; si no hay nada que hacer, reintenta con margen reducido."""
    res = planificar(odom, meta, dir_, visitado, negra, INFLA)
    return res if res[2] != "FIN" else planificar(odom, meta, dir_, visitado, negra, INFLA_MIN)


# Sensores y control
def sectores(laser):
    """Distancia libre delante y detrás (corredor del ancho del robot) y media a izquierda / derecha.
    Un obstáculo cuenta como 'delante' solo si está más allá de X0: una pared al costado no es frente."""
    r = np.array(laser.values, dtype=float)
    ang = np.arctan2(np.sin(angulos(laser)), np.cos(angulos(laser)))
    r = np.where(np.isfinite(r) & (r > laser.minRange), r, laser.maxRange)

    x, y = r * np.cos(ang), r * np.sin(ang)                   # hacia delante / lateral
    lat = np.abs(y) < ANCHO
    delante, detras = lat & (x > X0), lat & (x < -X0)
    frente = float(x[delante].min()) if delante.any() else laser.maxRange
    atras = float((-x[detras]).min()) if detras.any() else laser.maxRange

    def media(a, b):
        s = r[(ang > a) & (ang < b)]
        return float(s.mean()) if s.size else laser.maxRange

    return frente, media(0.2, 1.2), media(-1.2, -0.2), atras


def seguir(camino, odom, frente, girando):
    """Avanza corrigiendo suave; solo gira parado si el error de rumbo es grande (con histéresis)."""
    xo, yo = a_mundo(*camino[min(LOOK, len(camino) - 1)])
    err = wrap(math.atan2(yo - odom.y, xo - odom.x) - odom.yaw)
    girando = abs(err) > (GIRO_OFF if girando else GIRO_ON)
    if girando:
        return 0.0, math.copysign(min(W_TURN_MAX, max(0.6, 2.0 * abs(err))), err), True
    fac = min(1.0, max(V_MIN_FRAC, (frente - D_STOP) / (D_SLOW - D_STOP)))     # frena al acercarse
    v = V_MAX * max(0.4, math.cos(err)) * fac
    return v, float(np.clip(1.2 * err, -W_CURVA, W_CURVA)), False


def marcar(mascara, celda, rad=VISTA):
    mascara[max(celda[0] - rad, 0):celda[0] + rad + 1, max(celda[1] - rad, 0):celda[1] + rad + 1] = True


# Programa principal
origen, A = calibrar_mapa()
A_inv = np.linalg.inv(A)
PARED_MIN_C = max(4, int(math.ceil(PARED_MIN_M * np.linalg.norm(A, axis=0).mean() / (K * PARED_P))))

negra = np.zeros((GH, GW), dtype=bool)       # zonas ya visitadas / inalcanzables
visitado = np.zeros((GH, GW), dtype=bool)    # zonas ya recorridas (para elegir dirección en BUSCAR)
modo, dir_ = "BUSCAR", None
camino = meta = ultima_pose = ref = None     # ref: (x, y, it) para el detector de atasco
girando = fin = False
calib, muestras = True, []                   # calibración del láser: avanzar 0.4 m, girar 0.5 rad
it = iter_meta = escape = reintentos = huida = 0
giro_esc, esc_hist, recorrido, w_ord = 1.0, [], 0.0, 0.0

odom = leer_odom()
yaw_prev, prev_xy = odom.yaw, (odom.x, odom.y)

while True:
    odom = leer_odom()
    laser = HAL.getLaserData()
    w_med = wrap(odom.yaw - yaw_prev) / 0.1
    recorrido += math.hypot(odom.x - prev_xy[0], odom.y - prev_xy[1])
    yaw_prev, prev_xy = odom.yaw, (odom.x, odom.y)

    # 1. Mapa: solo con observaciones independientes (hay movimiento y no gira deprisa)
    mover = ultima_pose is None or (
        (math.hypot(odom.x - ultima_pose[0], odom.y - ultima_pose[1]) > MIN_DIST or
         abs(wrap(odom.yaw - ultima_pose[2])) > MIN_GIRO)
        and abs(w_med) <= W_MAP_MAX and abs(w_ord) <= W_MAP_MAX)
    if mover and not calib:
        actualizar_mapa(laser, odom)
        ultima_pose = (odom.x, odom.y, odom.yaw)

    br, bc = bloque_robot(odom)
    visitado[max(br - 2, 0):br + 3, max(bc - 2, 0):bc + 3] = True

    # 2. Exploración y control
    v, w = 0.0, 0.0
    if not fin:
        frente, izq, der, atras = sectores(laser)

        if calib:                                                   # calibración del láser
            muestra = (odom.x, odom.y, odom.yaw, np.array(laser.values, dtype=float))
            if not muestras:
                muestras.append(muestra)
            if len(muestras) == 1:                                  # fase 1: avanzar ~0.4 m en recta
                if math.hypot(odom.x - muestras[0][0], odom.y - muestras[0][1]) < 0.40 \
                        and it < 80 and frente > D_STOP:
                    v = 0.15
                else:
                    muestras.append(muestra)
            elif abs(wrap(odom.yaw - muestras[1][2])) < 0.5 and it < 200:   # fase 2: girar ~0.5 rad
                w = 0.4
            else:
                muestras.append(muestra)
                OFFSET, MIRROR = calibrar_laser(muestras, laser)
                calib = False
        else:
            # Detector de atasco: casi no se ha movido en T_ATASCO iteraciones
            atascado = False
            if escape == 0 and huida == 0:
                if ref is None:
                    ref = (odom.x, odom.y, it)
                elif it - ref[2] >= T_ATASCO:
                    atascado = math.hypot(odom.x - ref[0], odom.y - ref[1]) < D_ATASCO
                    ref = (odom.x, odom.y, it)
            else:
                ref = None

            # Obstáculo delante o atasco: escape comprometido (descarta la meta actual)
            if escape == 0 and huida == 0 and (frente < D_STOP or atascado):
                escape = ESC_BACK + ESC_TURN_MAX
                giro_esc = 1.0 if izq >= der else -1.0
                if modo in ("PARED", "EXPLORAR") and meta is not None:
                    marcar(negra, meta)
                camino = meta = dir_ = None
                esc_hist = [t for t in esc_hist if it - t < VENTANA_ESC] + [it]
                if len(esc_hist) >= RACHA_ESC:                      # varios escapes seguidos: huir recto después
                    huida, esc_hist = HUIDA_IT, []

            if escape > 0:
                if escape > ESC_TURN_MAX:                           # fase 1: marcha atrás si detrás hay hueco
                    if atras > D_ATRAS and frente < 0.7:
                        v = -0.2
                    else:
                        escape = ESC_TURN_MAX
                else:                                               # fase 2: girar hasta tener el frente libre
                    w = giro_esc * 0.8
                    if escape < ESC_TURN_MAX - 4 and frente > D_LIBRE_ESC:
                        escape = 0
                escape = max(escape - 1, 0)
            elif huida > 0:                                         # huida: avanzar recto si hay hueco
                v = 0.3 if frente > 0.9 else 0.0
                huida -= 1
            else:
                if meta is not None:                                # meta alcanzada o demasiado tiempo
                    iter_meta += 1
                    xm, ym = a_mundo(*meta)
                    if math.hypot(xm - odom.x, ym - odom.y) < 0.6 or iter_meta > IT_META_MAX:
                        if modo in ("PARED", "EXPLORAR"):
                            marcar(negra, meta)
                        else:
                            dir_ = None
                        camino = meta = None

                if camino is None or it % 20 == 0:                  # replanificar cada 2 s
                    nuevo, nueva_meta, modo2, dir_ = planificar_robusto(odom, meta, dir_, visitado, negra)
                    if modo2 == "FIN":
                        if reintentos < 3:                          # antes de rendirse, reintento sin lista negra
                            reintentos += 1
                            negra[:] = False
                            camino = meta = dir_ = None
                        else:
                            fin = True
                            print("Mapa terminado: no quedan zonas por explorar.")
                            print("Tiempo aprox.: %.0f s | recorrido: %.0f m" % (it * 0.1, recorrido))
                    else:
                        if nueva_meta != meta:
                            iter_meta = 0
                        camino, meta, modo = nuevo, nueva_meta, modo2

                if not fin and camino is not None:
                    v, w, girando = seguir(camino, odom, frente, girando)

    HAL.setV(v)
    HAL.setW(w)
    w_ord = w

    # 3. Mostrar el mapa cada segundo
    if it % 10 == 0:
        WebGUI.setUserMap(a_imagen())

    it += 1
    Frequency.tick(10)
