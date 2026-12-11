import HAL
import WebGUI
import Frequency
import math
import time
import numpy as np


# Parámetros
MAP_URL = '/resources/exercises/montecarlo_laser_loc/images/mapgrannyannie.png'
RATE = 10                       # Hz del bucle principal

# Población de partículas 
N_MAX = 1500                    # máximo de partículas (cuando está perdido)
N_MIN = 150                     # mínimo de partículas (cuando está localizado)
N_BEAMS = 18                    # rayos del láser que se usan (de los 180)

# Modelo de movimiento (ruido gaussiano de la odometría) 
A1 = 0.1                        # ruido del giro según el giro
A2 = 0.05                       # ruido del giro según la distancia
A3 = 0.1                        # ruido de la distancia según la distancia
A4 = 0.05                       # ruido de la distancia según el giro
MOVE_THR = 0.15                 # m y rad: solo se actualiza si el robot se ha movido más
LASER_DELAY = 0.5               # s: el láser llega con retraso respecto a la odometría

# Modelo de observación láser 
SIGMA = 0.3                     # m: desviación típica del error de medida
Z_HIT = 0.7                     # peso de la parte gaussiana (medida correcta)
Z_RAND = 0.3                    # peso de la parte uniforme (medida aleatoria)
RAY_STEP = 3                    # paso del rayo teórico, en celdillas
TEMPER = 3.0                    # suaviza los pesos (los rayos no son independientes)

# Recuperación cuando se pierde 
LOST_Q = 0.05                   # calidad mínima aceptable
LOST_ITERS = 10                 # veces seguidas con mala calidad -> reinicio aleatorio
ALPHA_SLOW = 0.02               # media lenta de la verosimilitud
ALPHA_FAST = 0.2                # media rápida de la verosimilitud
MAX_RANDOM = 0.05               # máximo de partículas aleatorias que se inyectan

# Tamaño adaptativo
KLD_EPS = 0.05                  # error máximo permitido
KLD_Z = 2.33                    # cuantil de la normal 
KLD_BIN_XY = 0.3                # m: tamaño de celda del histograma en x e y
KLD_BIN_TH = 15.0               # grados: tamaño de celda del histograma en ángulo

# Estimación de la pose y certeza 
EST_RADIUS = 1.0                # m: entorno de la mejor partícula para estimar la pose
LOC_SPREAD = 0.3                # m: dispersión máxima para decir "LOCALIZADO"
LOC_CONF = 0.8                  # confianza mínima para decir "LOCALIZADO"
LOC_TRAVEL = 2.0                # m recorridos mínimos para decir "LOCALIZADO"

rng = np.random.default_rng()


def wrap(a):
    """Lleva los ángulos al intervalo [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


# Mapa
img = np.asarray(WebGUI.getMap(MAP_URL))

# A veces la imagen llega con valores en [0, 1] en vez de [0, 255]
if img.dtype.kind == 'f' and img.max() <= 1.0:
    img = img * 255.0

# occ[fila, columna] = True si hay un obstáculo
occ = img[:, :, :3].mean(axis=2) < 128
if img.shape[2] == 4:
    occ &= img[:, :, 3] > 127

H, W = occ.shape
libres = np.argwhere(~occ)      # lista de (fila, columna) de las celdillas libres

# mapToPose recibe (fila, columna). Con 3 puntos sacamos la transformación:
#     mundo = A · [fila, columna] + P0
P0 = np.array(WebGUI.mapToPose(0, 0, 0)[:2], dtype=float)
p_fila = np.array(WebGUI.mapToPose(1000, 0, 0)[:2], dtype=float)
p_col = np.array(WebGUI.mapToPose(0, 1000, 0)[:2], dtype=float)

A = np.column_stack(((p_fila - P0) / 1000,
                     (p_col - P0) / 1000))
A_INV = np.linalg.inv(A)
RES = math.sqrt(abs(np.linalg.det(A)))      # metros por celdilla


def world_to_cell(x, y):
    """Metros -> (fila, columna) del mapa."""
    fila_col = A_INV @ np.stack((x - P0[0], y - P0[1]))
    return fila_col[0], fila_col[1]


def cell_to_world(fila, col):
    """(fila, columna) del mapa -> metros."""
    xy = A @ np.stack((fila, col)) + P0.reshape(2, 1)
    return xy[0], xy[1]


# Población inicial
# n partículas (x, y, yaw) repartidas por el espacio libre, con el mismo peso.
def init_particles(n):
    i = rng.integers(0, len(libres), size=n)
    fila = libres[i, 0] + rng.random(n)
    col = libres[i, 1] + rng.random(n)

    x, y = cell_to_world(fila, col)
    yaw = rng.uniform(-np.pi, np.pi, n)
    w = np.full(n, 1.0 / n)
    return x, y, yaw, w


# Modelo de movimientos
# la odometría da un incremento (giro, distancia, giro). Cada partícula aplica ese movimiento con SU PROPIA muestra de ruido gaussiano (una en el ángulo y otra en la distancia).
def odom_increment(prev, cur):
    dx = cur[0] - prev[0]
    dy = cur[1] - prev[1]
    trans = math.hypot(dx, dy)

    if trans < 0.01:
        rot1 = 0.0                  # casi sin avance: el rumbo no es fiable
    else:
        rot1 = wrap(math.atan2(dy, dx) - prev[2])

    rot2 = wrap(cur[2] - prev[2] - rot1)
    return rot1, trans, rot2


def motion_update(x, y, yaw, rot1, trans, rot2):
    n = len(x)

    ruido_rot1 = rng.normal(0, A1 * abs(rot1) + A2 * trans + 0.005, n)
    ruido_dist = rng.normal(0, A3 * trans + A4 * (abs(rot1) + abs(rot2)) + 0.005, n)
    ruido_rot2 = rng.normal(0, A1 * abs(rot2) + A2 * trans + 0.005, n)

    r1 = rot1 - ruido_rot1
    d = trans - ruido_dist
    r2 = rot2 - ruido_rot2

    x_nuevo = x + d * np.cos(yaw + r1)
    y_nuevo = y + d * np.sin(yaw + r1)
    yaw_nuevo = wrap(yaw + r1 + r2)
    return x_nuevo, y_nuevo, yaw_nuevo


# Modelo de observación
# Desde cada partícula se traza el láser TEÓRICO sobre el mapa (distancia hasta la primera pared) 
# Se compara con el láser real: una gaussiana más una componente uniforme.
def laser_teorico(x, y, yaw, ang, max_range):
    n = len(x)
    nb = len(ang)

    # Punto de partida de cada rayo (en celdillas)
    fila0, col0 = world_to_cell(x, y)

    # Dirección de cada rayo (en celdillas)
    a = yaw[:, None] + ang[None, :]
    dfila = A_INV[0, 0] * np.cos(a) + A_INV[0, 1] * np.sin(a)
    dcol = A_INV[1, 0] * np.cos(a) + A_INV[1, 1] * np.sin(a)
    norma = np.hypot(dfila, dcol)

    dfila = (dfila / norma).ravel().astype(np.float32)
    dcol = (dcol / norma).ravel().astype(np.float32)
    fila0 = np.repeat(fila0, nb).astype(np.float32)
    col0 = np.repeat(col0, nb).astype(np.float32)

    dist = np.full(n * nb, max_range, dtype=np.float32)
    vivos = np.arange(n * nb)               # rayos que todavía no han chocado

    pasos = int(math.ceil(max_range / (RES * RAY_STEP)))
    for k in range(1, pasos + 1):
        t = k * RAY_STEP
        f = fila0 + dfila * t
        c = col0 + dcol * t

        # Choca si sale del mapa o entra en un obstáculo
        choca = (f < 0) | (f >= H) | (c < 0) | (c >= W)
        f_ok = np.clip(f, 0, H - 1).astype(int)
        c_ok = np.clip(c, 0, W - 1).astype(int)
        choca |= occ[f_ok, c_ok]

        if choca.any():
            dist[vivos[choca]] = min(t * RES, max_range)

            # Nos quedamos solo con los rayos que siguen avanzando
            sigue = ~choca
            vivos = vivos[sigue]
            fila0 = fila0[sigue]
            col0 = col0[sigue]
            dfila = dfila[sigue]
            dcol = dcol[sigue]

            if vivos.size == 0:
                break

    return dist.reshape(n, nb)


def log_likelihood(x, y, yaw, medido, ang, max_range):
    teorico = laser_teorico(x, y, yaw, ang, max_range)
    dz = medido[None, :] - teorico

    parte_gauss = Z_HIT * np.exp(-0.5 * (dz / SIGMA) ** 2) / (SIGMA * math.sqrt(2 * math.pi))
    parte_uniforme = Z_RAND / max_range
    p = parte_gauss + parte_uniforme

    # Suma de logaritmos = producto de probabilidades de todos los rayos
    return np.log(p).sum(axis=1)


# Ruleta y tamaño adaptativo
# la ruleta elige partículas con probabilidad proporcional a su peso (nueva población). KLD decide cuántas conservar según cuántas celdas del espacio de estados ocupan.
def roulette(w, m):
    acumulado = np.cumsum(w)
    bolas = rng.random(m) * acumulado[-1]
    elegidas = np.searchsorted(acumulado, bolas)
    return np.minimum(elegidas, len(w) - 1)


def kld_size(x, y, yaw, n_min):
    nth = int(round(360.0 / KLD_BIN_TH))

    # Celda del histograma (x, y, ángulo) en la que cae cada partícula
    ix = np.floor(x / KLD_BIN_XY).astype(np.int64) + 5000
    iy = np.floor(y / KLD_BIN_XY).astype(np.int64) + 5000
    ith = np.floor((wrap(yaw) + np.pi) / (2 * np.pi) * nth).astype(np.int64) % nth
    celda = (ix * 10000 + iy) * 100 + ith

    # Marcamos la primera partícula de cada celda y contamos celdas ocupadas
    nueva = np.zeros(len(x))
    primeras = np.unique(celda, return_index=True)[1]
    nueva[primeras] = 1.0
    k = np.maximum(np.cumsum(nueva) - 1.0, 1.0)

    # Partículas necesarias para tantas celdas ocupadas
    a = 2.0 / (9.0 * k)
    necesarias = (k / (2 * KLD_EPS)) * (1 - a + np.sqrt(a) * KLD_Z) ** 3

    ok = np.arange(1, len(x) + 1) >= necesarias
    if ok.any():
        n = int(np.argmax(ok)) + 1
    else:
        n = len(x)

    return int(np.clip(n, n_min, N_MAX))


# Estimación de la pose
# media ponderada de las partículas cercanas a la de mayor peso (el ángulo con media circular).
def estimate_pose(x, y, yaw, w):
    mejor = int(np.argmax(w))
    distancia = np.hypot(x - x[mejor], y - y[mejor])
    cerca = distancia < EST_RADIUS

    wc = w[cerca]
    confianza = float(wc.sum())

    ex = (wc * x[cerca]).sum() / confianza
    ey = (wc * y[cerca]).sum() / confianza

    seno = (wc * np.sin(yaw[cerca])).sum()
    coseno = (wc * np.cos(yaw[cerca])).sum()
    eyaw = math.atan2(seno, coseno)

    error2 = (x[cerca] - ex) ** 2 + (y[cerca] - ey) ** 2
    dispersion = math.sqrt((wc * error2).sum() / confianza)

    return ex, ey, eyaw, dispersion, confianza


# Movimiento del robot
# Avanza y, si hay un obstáculo delante, gira hacia el lado con más espacio.
# Láser: índice 0 = derecha, 90 = frente, 180 = izquierda.
girando = False
sentido = 1.0


def wander(vals):
    global girando, sentido

    frente = float(vals[70:111].min())

    if (not girando and frente < 0.7) or (girando and frente < 1.2):
        if not girando:
            izquierda = vals[100:160].mean()
            derecha = vals[20:80].mean()
            sentido = 1.0 if izquierda > derecha else -1.0
        girando = True
        HAL.setV(0.0)
        HAL.setW(0.8 * sentido)
    else:
        girando = False
        HAL.setV(0.4)
        HAL.setW(0.0)


def odom_en(hist, t):
    """Odometría más reciente anterior al instante t (compensa el retraso del láser)."""
    elegida = hist[0]
    for h in hist:
        if h[0] <= t:
            elegida = h
    return elegida[1:]


# Bucle principal
px, py, pyaw, pw = init_particles(N_MAX)

od = HAL.getOdom()
last_odom = (od.x, od.y, od.yaw)
hist = []                               # historial de odometría (retraso del láser)

est = (0.0, 0.0, 0.0, 99.0, 0.0)        # x, y, yaw, dispersión, confianza
estado = "buscando"
quality = 0.0
travel = 0.0                            # metros recorridos desde el inicio o el reinicio

lost = 0
w_slow = None
w_fast = None
primera = True

while True:
    # Lectura del láser 
    laser = HAL.getLaserData()
    if len(laser.values) < 180:
        Frequency.tick(RATE)
        continue

    max_range = float(getattr(laser, 'maxRange', 10.0))
    if not 0.5 < max_range < 100.0:
        max_range = 10.0

    vals = np.array(laser.values, dtype=np.float32)
    vals = np.nan_to_num(vals, nan=max_range, posinf=max_range, neginf=0.0)
    vals = np.clip(vals, 0.0, max_range)

    wander(vals)

    # Incremento de odometría (con el retraso del láser compensado) 
    od = HAL.getOdom()
    now = time.time()
    hist.append((now, od.x, od.y, od.yaw))
    while len(hist) > 2 and hist[1][0] < now - LASER_DELAY - 1.0:
        hist.pop(0)

    cur_odom = odom_en(hist, now - LASER_DELAY)
    rot1, trans, rot2 = odom_increment(last_odom, cur_odom)

    giro = abs(wrap(cur_odom[2] - last_odom[2]))
    moved = trans > MOVE_THR or giro > MOVE_THR

    if moved or primera:
        # 1. Movimiento de las partículas
        if not primera:
            px, py, pyaw = motion_update(px, py, pyaw, rot1, trans, rot2)
        travel += trans
        last_odom = cur_odom
        primera = False

        # 2. Observación: pesos de las partículas
        idx = np.linspace(0, 179, N_BEAMS).astype(int)
        ang = np.radians(idx - 90).astype(np.float32)
        ll = log_likelihood(px, py, pyaw, vals[idx], ang, max_range)

        best = float(ll.max())
        pw = np.exp((ll - best) / TEMPER)
        pw /= pw.sum()

        p_peak = Z_HIT / (SIGMA * math.sqrt(2 * math.pi)) + Z_RAND / max_range
        quality = math.exp(best / N_BEAMS) / p_peak     # 1 = encaja casi perfecto

        # Pose estimada: con los pesos, ANTES de remuestrear
        est = estimate_pose(px, py, pyaw, pw)
        localizado = est[3] < LOC_SPREAD and est[4] > LOC_CONF and travel >= LOC_TRAVEL
        estado = "LOCALIZADO" if localizado else "buscando"

        # Verosimilitud media rápida y lenta: si cae de golpe,
        # se inyectan partículas aleatorias
        w_avg = float(np.mean(np.exp(ll / N_BEAMS))) / p_peak
        if w_slow is None:
            w_slow = w_avg
            w_fast = w_avg
        else:
            w_slow = w_slow + ALPHA_SLOW * (w_avg - w_slow)
            w_fast = w_fast + ALPHA_FAST * (w_avg - w_fast)

        if w_slow > 1e-9:
            p_random = min(MAX_RANDOM, max(0.0, 1.0 - w_fast / w_slow))
        else:
            p_random = 0.0

        # 3. Población degenerada -> reinicio aleatorio
        if quality < LOST_Q:
            lost = lost + 1
        else:
            lost = 0

        if lost >= LOST_ITERS:
            print("Población degenerada: reinicio aleatorio")
            px, py, pyaw, pw = init_particles(N_MAX)
            lost = 0
            travel = 0.0
            w_slow = None
            w_fast = None
        else:
            # Ruleta: nueva población
            i = roulette(pw, N_MAX)
            nx = px[i]
            ny = py[i]
            nyaw = pyaw[i]

            # Tamaño adaptativo: mínimo pequeño si está localizado, grande si no
            n_min = N_MIN if localizado else N_MAX
            n = kld_size(nx, ny, nyaw, n_min)
            nx = nx[:n]
            ny = ny[:n]
            nyaw = nyaw[:n]

            # Inyección de partículas aleatorias
            azar = rng.random(n) < p_random
            if azar.any():
                nx[azar], ny[azar], nyaw[azar], _ = init_particles(int(azar.sum()))

            # Pequeño ruido para mantener diversidad
            px = nx + rng.normal(0, 0.02, n)
            py = ny + rng.normal(0, 0.02, n)
            pyaw = wrap(nyaw + rng.normal(0, 0.01, n))
            pw = np.full(n, 1.0 / n)

        pose = est[:3]

    else:
        # Entre actualizaciones la pose avanza con la odometría,
        # así hay una pose estimada en CADA iteración
        pose_x = est[0] + trans * math.cos(est[2] + rot1)
        pose_y = est[1] + trans * math.sin(est[2] + rot1)
        pose_yaw = wrap(est[2] + rot1 + rot2)
        pose = (pose_x, pose_y, pose_yaw)

    # 4. Salida: pose estimada por consola y en el visualizador
    print("[%s] Pose estimada: x=%.2f y=%.2f yaw=%.2f | dispersion=%.2f m | "
          "confianza=%.2f | N=%d | calidad=%.2f"
          % (estado, pose[0], pose[1], pose[2], est[3], est[4], len(px), quality))

    m = min(len(px), 2000)
    peso_visual = pw[:m] / pw[:m].max()
    particulas = np.column_stack((px[:m], py[:m], pyaw[:m], peso_visual))
    WebGUI.showParticles(particulas.tolist())
    WebGUI.showPosition(pose[0], pose[1], pose[2])

    Frequency.tick(RATE)
