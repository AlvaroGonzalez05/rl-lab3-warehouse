"""Diseño de la recompensa (Práctica 3 · Sesión 2 · RL IMAT).

El entorno llama a ``recompensa`` en cada paso, después de aplicar la acción, y
devuelve lo que esta función calcule como ``reward`` de ``env.step``. Lo que
decidáis aquí define la tarea que el agente aprende de verdad: comprobad que,
en cada entorno, maximizar el retorno coincide con lo que queréis (coger un
objeto, o entregarlo en la zona, sin chocar y en el menor número de pasos).

Seguramente necesitéis una recompensa distinta en cada entorno. Podéis
programar varias funciones con esta misma firma y pasar la que toque al crear
el entorno: ``WarehouseEnv(**ENTORNOS[2], recompensa=mi_recompensa_2)``.

Si necesitáis la geometría del almacén, importadla de ``env`` (``SHELVES``,
``DELIVERY_AREA``, ``FIXED_OBJECTS``, ``WIDTH``, ``HEIGHT``...).
"""
"""
Propuesta P4: distancia geodésica al objeto más cercano, en forma de diferencia de potencial.

    R = 0.1 · [ base(evento) + γ·Φ(s') − Φ(s) ],   γ = 0.99,   Φ = 0 en estados terminales

    Entorno 1:     Φ(s) = −3 · d_obj(s)
    Entornos 2, 3: Φ(s) = −[ (1−α)·(48 + d_obj(s)) + α·d_goal(s) ]

- α = agent_has_object.
- d_obj = distancia geodésica (en pasos de 0.25 m, rodeando estanterías) al disco de recogida
  (0.8 m) del objeto más cercano; d_goal = geodésica a la zona de entrega.
- base: −1 por paso, +100 al recoger (entorno 1) o entregar (2, 3), −100 al chocar o soltar fuera.

Uso: WarehouseEnv(**ENTORNOS[2], recompensa=recompensa_2)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from env import AGENT_RADIUS, AGENT_STEP, PICKUP_DISTANCE, in_delivery, is_collision

GAMMA = 0.99
ESCALA = 0.1
PARAMS = {
    #     paso, objetivo, choque, soltar fuera, k, C
    1: dict(step=-1.0, goal=100.0, crash=-100.0, bad_drop=-100.0, k=3.0, C=0.0),
    2: dict(step=-1.0, goal=100.0, crash=-100.0, bad_drop=-100.0, k=1.0, C=48.0),
    3: dict(step=-1.0, goal=100.0, crash=-100.0, bad_drop=-100.0, k=1.0, C=48.0),
}

# ---------------------------------------------------------------- distancias geodésicas
# Rejilla de 5 cm; un nodo por celda cuyo centro es una posición libre del agente; vecinos 4-conexos
# (el agente se mueve en ejes). Cada campo es un Dijkstra multi-fuente desde el conjunto objetivo.
_H = 0.05
_N = int(round(10.0 / _H))
_C = (np.arange(_N) + 0.5) * _H
_CX, _CY = np.meshgrid(_C, _C, indexing="ij")
_FREE = ~np.vectorize(is_collision)(_CX, _CY)
_IDX = -np.ones((_N, _N), int)
_IDX[_FREE] = np.arange(_FREE.sum())


def _grafo():
    filas, cols = [], []
    for di, dj in ((1, 0), (0, 1)):
        a, b = _IDX[: _N - di, : _N - dj], _IDX[di:, dj:]
        ok = (a >= 0) & (b >= 0)
        filas.append(a[ok])
        cols.append(b[ok])
    r, c = np.concatenate(filas), np.concatenate(cols)
    n = int(_FREE.sum())
    return coo_matrix((np.full(2 * len(r), _H), (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()


_G = _grafo()


def _campo(mascara):
    d = dijkstra(_G, directed=False, indices=_IDX[mascara & _FREE], min_only=True)
    out = np.full((_N, _N), np.inf)
    out[_FREE] = d / AGENT_STEP  # en pasos
    return out


_ZONA = _campo(np.vectorize(in_delivery)(_CX, _CY))


@lru_cache(maxsize=4096)
def _campo_objeto(ox, oy):
    """Disco de recogida de un objeto; se calcula una vez por posición (entorno 3: por episodio)."""
    return _campo(np.hypot(_CX - ox, _CY - oy) <= PICKUP_DISTANCE + AGENT_RADIUS)


def _celda(x, y):
    i, j = min(_N - 1, max(0, int(x / _H))), min(_N - 1, max(0, int(y / _H)))
    if not _FREE[i, j]:  # posición libre en una celda marcada como ocupada: celda libre vecina
        i0, j0 = max(0, i - 2), max(0, j - 2)
        ii, jj = np.nonzero(_FREE[i0: i + 3, j0: j + 3])
        k = np.argmin((ii + i0 - i) ** 2 + (jj + j0 - j) ** 2)
        i, j = i0 + ii[k], j0 + jj[k]
    return i, j


def d_obj(o):
    c = _celda(float(o[0]), float(o[1]))
    return min(_campo_objeto(round(float(o[2 + 2 * m]), 3), round(float(o[3 + 2 * m]), 3))[c] for m in range(3))


def d_goal(o):
    return _ZONA[_celda(float(o[0]), float(o[1]))]


# ---------------------------------------------------------------- recompensas
def _crear(entorno):
    p = PARAMS[entorno]
    terminales = {"choque", "entrega", "entrega_fallida"} | ({"recogida"} if entorno == 1 else set())
    base = {"choque": p["crash"], "entrega_fallida": p["bad_drop"], "entrega": p["goal"]}
    if entorno == 1:
        base["recogida"] = p["goal"]

    def phi(o):
        if o[8]:  # lleva objeto
            return -p["k"] * d_goal(o)
        return -p["k"] * (p["C"] + d_obj(o))

    def recompensa(obs, accion, nueva_obs, evento):
        """R = 0.1·[base + γ·Φ(s') − Φ(s)], con Φ = 0 si el episodio termina."""
        phi_nueva = 0.0 if evento in terminales else phi(nueva_obs)
        return ESCALA * (base.get(evento, p["step"]) + GAMMA * phi_nueva - phi(obs))

    recompensa.__name__ = f"recompensa_{entorno}"
    return recompensa


recompensa_1 = _crear(1)
recompensa_2 = _crear(2)
recompensa_3 = _crear(3)
recompensa = recompensa_1  # la que usa WarehouseEnv por defecto
