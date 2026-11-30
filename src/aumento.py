"""Aumento de datos: escenarios plausibles alrededor de cada ventana real.

Cada escenario multiplica los 12 flujos por
  - un factor global (sube o baja la demanda de toda la intersección) y
  - un factor por movimiento (cambia la mezcla entre movimientos),
ambos log-normales con media 1. La etiqueta se recalcula con Webster.
"""
import numpy as np
import pandas as pd


def aumenta(ventanas, n_por_ventana=200, sigma_global=0.10, sigma_mov=0.15, semilla=2035):
    rng = np.random.default_rng(semilla)
    cols_q = [c for c in ventanas.columns if c.startswith("q")]
    Q = ventanas[cols_q].to_numpy(float)
    filas = []
    for i, q in enumerate(Q):
        fg = rng.lognormal(-sigma_global**2 / 2, sigma_global, size=(n_por_ventana, 1))
        fm = rng.lognormal(-sigma_mov**2 / 2, sigma_mov, size=(n_por_ventana, len(q)))
        nuevos = q * fg * fm
        d = pd.DataFrame(nuevos, columns=cols_q)
        d.insert(0, "id_ventana", ventanas.index[i])
        d.insert(1, "periodo", ventanas["periodo"].iloc[i])
        d.insert(2, "real", False)
        filas.append(d)
    return pd.concat(filas, ignore_index=True)
