"""Construcción de etiquetas (tiempos de verde) con el método de Webster.

Todos los supuestos viven en SUPUESTOS para poder cambiarlos en un solo lugar
cuando SEMEX o el profesor confirmen los valores reales.
"""
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Geometría de Int. 02 reconstruida del croquis y de la hoja 'Vol. Dir.'
# (las 4 entradas y las 4 salidas del croquis cuadran exactamente).
# Accesos: SO, SE, NE, NO (por dónde entra el vehículo).
# ---------------------------------------------------------------------------
MOVIMIENTOS_INT02 = pd.DataFrame({
    "movimiento": range(1, 13),
    "acceso":  ["SO"] * 3 + ["SE"] * 3 + ["NE"] * 3 + ["NO"] * 3,
    "destino": ["NO", "NE", "SE", "SO", "NO", "NE", "SE", "SO", "NO", "NE", "SE", "SO"],
    "giro":    ["izquierda", "frente", "derecha"] * 2 + ["izquierda", "frente", "derecha"] * 2,
})
# Con circulación por la derecha: desde SO (rumbo NE) la izquierda es NO y la derecha SE, etc.

SUPUESTOS = {
    # Factores de equivalencia a vehículo ligero (veh-eq)
    "equivalencias": {"autos": 1.0, "camionetas": 1.0, "btr": 2.0, "bus": 2.0, "bici": 0.5,
                      "c2": 1.5, "c3": 2.5, "c4": 2.5, "c5": 2.5, "c6": 2.5, "c7": 2.5,
                      "c8": 2.5, "c9": 2.5, "motos": 0.5},
    # Plan de 2 fases: cada fase atiende un eje (par de accesos opuestos)
    "fases": {"A": ["SO", "NE"], "B": ["NO", "SE"]},
    "carriles": {"SO": 2, "NE": 2, "NO": 2, "SE": 2},
    "saturacion_por_carril": 1800.0,    # veh-eq/h de verde por carril
    "perdido_por_fase": 4.0,            # s (arranque + despeje)
    "ciclo": 90.0,                      # s, ciclo fijo del caso principal
    "verde_min": 10.0,                  # s
    "ciclo_min": 60.0, "ciclo_max": 150.0,   # límites para la variante de ciclo óptimo
}


def volumen_equivalente(conteos, eq=None):
    """Agrega la columna 'veq' (veh-eq por intervalo de 15 min)."""
    eq = eq or SUPUESTOS["equivalencias"]
    out = conteos.copy()
    out["veq"] = sum(out[c] * f for c, f in eq.items())
    return out


def ventanas_horarias(conteos_veq, ancho=4):
    """Ventanas móviles de 1 h (4 intervalos) que avanzan 15 min, dentro de cada periodo.

    Devuelve una fila por ventana con el flujo de cada movimiento en veh-eq/h.
    """
    tabla = conteos_veq.pivot_table(index=["periodo", "inicio"], columns="movimiento",
                                    values="veq", aggfunc="sum")
    filas = []
    for periodo, g in tabla.groupby(level="periodo", sort=False):
        g = g.droplevel("periodo").sort_index()
        for k in range(len(g) - ancho + 1):
            bloque = g.iloc[k:k + ancho]
            fila = bloque.sum().to_dict()        # 4 intervalos de 15 min = veh-eq/h
            fila.update(periodo=periodo, inicio=bloque.index[0],
                        fin=_mas_15(bloque.index[-1]))
            filas.append(fila)
    v = pd.DataFrame(filas)
    v.columns = [f"q{c}" if isinstance(c, (int, np.integer)) else c for c in v.columns]
    cols_q = sorted([c for c in v.columns if c.startswith("q")], key=lambda c: int(c[1:]))
    return v[["periodo", "inicio", "fin"] + cols_q]


def _mas_15(hhmm):
    h, m = map(int, hhmm.split(":"))
    m += 15
    return f"{h + m // 60:02d}:{m % 60:02d}"


def flujos_por_acceso(Q, movimientos=MOVIMIENTOS_INT02):
    """Q: matriz (n, 12) de flujos por movimiento -> DataFrame (n, accesos) en veh-eq/h."""
    Q = np.asarray(Q, dtype=float)
    accesos = list(dict.fromkeys(movimientos["acceso"]))
    cols = {a: Q[:, (movimientos["acceso"] == a).to_numpy()].sum(axis=1) for a in accesos}
    return pd.DataFrame(cols)


def webster(Q, supuestos=None, movimientos=MOVIMIENTOS_INT02):
    """Verdes de Webster para cada fila de Q (n, 12 movimientos, veh-eq/h).

    Devuelve un DataFrame con y por fase, Y, verde por fase (ciclo fijo),
    split por fase y la variante de ciclo óptimo C0.
    """
    S = supuestos or SUPUESTOS
    acc = flujos_por_acceso(Q, movimientos)
    fases = S["fases"]
    n = len(fases)
    L = n * S["perdido_por_fase"]
    C = S["ciclo"]

    # Relación de flujo crítica de cada fase: el acceso más cargado por carril manda
    y = pd.DataFrame({
        f: np.max([acc[a] / (S["carriles"][a] * S["saturacion_por_carril"]) for a in accs], axis=0)
        for f, accs in fases.items()
    })
    Y = y.sum(axis=1)

    verde_util = C - L
    g = y.div(Y, axis=0) * verde_util
    g = _aplica_verde_minimo(g, verde_util, S["verde_min"])

    C0 = ((1.5 * L + 5) / (1 - Y)).where(Y < 1, np.inf).clip(S["ciclo_min"], S["ciclo_max"])

    out = pd.concat([acc.add_prefix("acc_"), y.add_prefix("y_")], axis=1)
    out["Y"] = Y
    out["saturada"] = Y >= 0.9
    for f in fases:
        out[f"g_{f}"] = g[f]
        out[f"split_{f}"] = g[f] / C
    out["C0"] = C0
    return out


def _aplica_verde_minimo(g, verde_util, gmin):
    """Si una fase queda bajo el mínimo, se fija en gmin y el resto se reparte proporcionalmente."""
    g = g.copy()
    bajo = g < gmin
    if not bajo.any().any():
        return g
    for i in g.index[bajo.any(axis=1)]:
        fila = g.loc[i]
        fijas = fila < gmin
        resto = verde_util - gmin * fijas.sum()
        libres = fila[~fijas]
        g.loc[i, fijas] = gmin
        g.loc[i, ~fijas] = libres / libres.sum() * resto
    return g


def verifica_restricciones(g, supuestos=None, tol=0.5):
    """Tabla booleana: verde mínimo por fase y suma de verdes + perdido = ciclo (± tol s)."""
    S = supuestos or SUPUESTOS
    g = pd.DataFrame(g)
    L = len(S["fases"]) * S["perdido_por_fase"]
    return pd.DataFrame({
        "verde_min": (g >= S["verde_min"] - 1e-9).all(axis=1),
        "suma_ciclo": (g.sum(axis=1) + L - S["ciclo"]).abs() <= tol,
    })
