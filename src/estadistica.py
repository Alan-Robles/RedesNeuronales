"""Pruebas estadísticas y beneficio operativo estimado del modelo final (prueba: tarde).

Uso:  .venv/bin/python src/estadistica.py
Escribe reports/estadistica_pruebas.csv, reports/estadistica_demora.csv y reports/estadistica_resumen.json.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import keras  # noqa: E402

from aumento import aumenta  # noqa: E402
from modelos import (COLS_Q, COLS_Y, RegresionLineal, RepartoFijo, RepartoIgual,  # noqa: E402
                     RepartoProporcional, aplica_verde_minimo, transforma)
from webster import SUPUESTOS, flujos_por_acceso, webster  # noqa: E402

SEL = json.loads((RAIZ / "reports" / "e3_seleccion.json").read_text())
META = json.loads((RAIZ / "models" / "int02_final" / "meta.json").read_text())
B = 10_000
rng = np.random.default_rng(2035)

datos = pd.read_csv(RAIZ / "data" / "processed" / "int02_dataset.csv")
train = datos[datos.particion == "train"].reset_index(drop=True)
test = datos[datos.particion == "test"].reset_index(drop=True)


def con_aumento(sigma, semilla=7):
    # Igual que en el E4
    if sigma == 0.15:
        return train
    reales = train[train.real].reset_index(drop=True)
    a = aumenta(reales[["periodo", "inicio", "fin"] + COLS_Q], 200, 0.10, sigma, semilla)
    a = pd.concat([a, webster(a[COLS_Q])], axis=1)
    return pd.concat([reales, a], ignore_index=True)


# --- Modelo final cargado desde disco (mismos pesos que el E4) ---
REDES = [keras.models.load_model(RAIZ / "models" / "int02_final" / f"miembro_{k}.keras")
         for k in range(META["n_miembros"])]


def red(Q):
    Z = transforma(Q, META["entrada"])
    s = [n.predict((Z - np.array(e["min"])) / (np.array(e["max"]) - np.array(e["min"])), verbose=0)
         for n, e in zip(REDES, META["escaladores"])]
    return np.mean(s, axis=0)


tb = con_aumento(SEL["base_aumento_sigma_mov"])
MODELOS = {
    "Reparto igual": RepartoIgual().fit(train[COLS_Q].values, train[COLS_Y].values).predict,
    "Plan fijo": RepartoFijo().fit(train[COLS_Q].values, train[COLS_Y].values).predict,
    "Proporcional al volumen": RepartoProporcional().predict,
    "Regresión lineal (flujos)": RegresionLineal().fit(train[COLS_Q].values, train[COLS_Y].values).predict,
    "Regresión lineal (proporciones)": RegresionLineal(entrada=SEL["base_entrada"]).fit(
        tb[COLS_Q].values, tb[COLS_Y].values).predict,
    "Red neuronal": red,
}

Q = test[COLS_Q].values
Yv = test[COLS_Y].values
P = {k: f(Q) for k, f in MODELOS.items()}
E = {k: p[:, 0] - Yv[:, 0] for k, p in P.items()}     # error en g_A (g_B = 82 − g_A: mismo error con signo contrario)
grupo = test.id_ventana.values
ventanas = np.unique(grupo)
idx_v = [np.where(grupo == v)[0] for v in ventanas]


def boot_cluster(f):
    """Bootstrap por bloques: re-muestrea ventanas (los escenarios de una ventana están correlacionados)."""
    out = np.empty(B)
    for b in range(B):
        sel = np.concatenate([idx_v[i] for i in rng.integers(0, len(idx_v), len(idx_v))])
        out[b] = f(sel)
    return np.percentile(out, [2.5, 97.5])


rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
er = E["Red neuronal"]
real = test.real.values

# --- 1. Pruebas pareadas red vs cada modelo base ---
filas = []
for k in MODELOS:
    if k == "Red neuronal":
        continue
    eb = E[k]
    d = np.abs(eb) - np.abs(er)                       # > 0: la red se equivoca menos
    w = stats.wilcoxon(np.abs(er), np.abs(eb), alternative="less")
    t = stats.ttest_rel(np.abs(er), np.abs(eb), alternative="less")
    # Prueba de signos por ventana (9 ventanas independientes): ¿en cuántas gana la red en MAE?
    gana = np.array([np.mean(np.abs(er[i])) < np.mean(np.abs(eb[i])) for i in idx_v])
    signo = stats.binomtest(int(gana.sum()), len(gana), 0.5, alternative="greater")
    # Ventanas reales (n = 9)
    wr = stats.wilcoxon(np.abs(er[real]), np.abs(eb[real]), alternative="less")
    ic = boot_cluster(lambda s: 1 - rmse(er[s]) / rmse(eb[s]))
    filas.append({
        "comparación": f"Red vs {k}",
        "RMSE red": rmse(er), "RMSE base": rmse(eb),
        "reducción RMSE %": 100 * (1 - rmse(er) / rmse(eb)),
        "IC95 reducción % (bootstrap por ventana)": f"[{100*ic[0]:.1f}, {100*ic[1]:.1f}]",
        "% escenarios red mejor": 100 * np.mean(d > 0),
        "Wilcoxon p (1809)": w.pvalue, "t pareada p (1809)": t.pvalue,
        "Cohen d (|e| pareado)": float(np.mean(d) / np.std(d, ddof=1)),
        "ventanas red mejor": f"{gana.sum()}/9", "signos p (9 ventanas)": signo.pvalue,
        "Wilcoxon p (9 reales)": wr.pvalue,
    })
pruebas = pd.DataFrame(filas)
pruebas.to_csv(RAIZ / "reports" / "estadistica_pruebas.csv", index=False)

# --- 2. Calidad del ajuste y sesgo de la red ---
ss_res = np.sum(er ** 2)
ss_tot = np.sum((Yv[:, 0] - Yv[:, 0].mean()) ** 2)
media_v = np.array([er[i].mean() for i in idx_v])
sesgo_t = stats.ttest_1samp(media_v, 0)               # sesgo medido con 9 ventanas (independientes)
eb_mejor = E["Regresión lineal (proporciones)"]
sesgo_base = stats.ttest_1samp(np.array([eb_mejor[i].mean() for i in idx_v]), 0)
ic_rmse_red = boot_cluster(lambda s: rmse(er[s]))
ic_rmse_base = boot_cluster(lambda s: rmse(eb_mejor[s]))
r_p = stats.pearsonr(P["Red neuronal"][:, 0], Yv[:, 0])
# Normalidad de los residuos (para justificar pruebas no paramétricas)
sh = stats.shapiro(rng.choice(er, 500, replace=False))

# --- 3. Beneficio operativo estimado: demora de Webster con cada plan ---
S = SUPUESTOS
C = S["ciclo"]
s_carril = S["saturacion_por_carril"] / 3600.0          # veh/s por carril
acc = flujos_por_acceso(pd.DataFrame(Q, columns=COLS_Q))  # veh-eq/h por acceso
fase_de = {a: f for f, accs in S["fases"].items() for a in accs}


def demora(G, A=None):
    A = acc if A is None else A
    """Demora media por vehículo (s/veh) con la fórmula de Webster (dos primeros términos ×0.9).

    Devuelve la demora ponderada por flujo y el grado de saturación máximo por escenario."""
    tot_d, tot_q, xmax = np.zeros(len(G)), np.zeros(len(G)), np.zeros(len(G))
    for a, f in fase_de.items():
        g = G[:, 0] if f == "A" else G[:, 1]
        lam = g / C
        q = A[a].values / 3600.0                       # veh/s
        cap = S["carriles"][a] * s_carril * lam
        x = np.minimum(q / cap, 0.999)
        qc = np.maximum(q / S["carriles"][a], 1e-9)       # por carril
        d = 0.9 * (C * (1 - lam) ** 2 / (2 * (1 - lam * x)) + x ** 2 / (2 * qc * (1 - x)))
        tot_d += d * A[a].values
        tot_q += A[a].values
        xmax = np.maximum(xmax, q / cap)
    return tot_d / tot_q, xmax


G = {k: aplica_verde_minimo(p) for k, p in P.items()}
G["Webster (referencia)"] = Yv
dem = {}
for k, g in G.items():
    d, x = demora(g)
    dem[k] = {"demora media s/veh": float(np.average(d, weights=acc.sum(axis=1))),
              "demora p95 s/veh": float(np.percentile(d, 95)),
              "x máx medio": float(np.mean(x)), "% escenarios x>0.9": float(100 * np.mean(x > 0.9))}
dem = pd.DataFrame(dem).T
d_red, _ = demora(G["Red neuronal"])
d_fijo, _ = demora(G["Plan fijo"])
d_ig, _ = demora(G["Reparto igual"])
dem.to_csv(RAIZ / "reports" / "estadistica_demora.csv")
w_dem = stats.wilcoxon(d_red, d_fijo, alternative="less")
ic_dem = boot_cluster(lambda s: 1 - np.average(d_red[s], weights=acc.sum(axis=1).values[s]) /
                      np.average(d_fijo[s], weights=acc.sum(axis=1).values[s]))
# Tiempo total perdido en la hora pico de la tarde (ventana real 17:30)
pico = test[(test.real) & (test.inicio == "17:30")].index[0]
veh_h = float(acc.sum(axis=1).iloc[pico])
horas = {k: float(demora(G[k][[pico]], acc.iloc[[pico]])[0][0] * veh_h / 3600) for k in ["Plan fijo", "Reparto igual", "Red neuronal"]}

resumen = {
    "n_prueba": int(len(test)), "n_ventanas": int(len(ventanas)),
    "R2_red": float(1 - ss_res / ss_tot), "pearson_r_red": float(r_p.statistic),
    "RMSE_red": rmse(er), "IC95_RMSE_red": ic_rmse_red.tolist(),
    "RMSE_base": rmse(eb_mejor), "IC95_RMSE_base": ic_rmse_base.tolist(),
    "sesgo_red_s": float(er.mean()), "sesgo_red_p_9ventanas": float(sesgo_t.pvalue),
    "sesgo_base_s": float(eb_mejor.mean()), "sesgo_base_p_9ventanas": float(sesgo_base.pvalue),
    "shapiro_p_residuos_red": float(sh.pvalue),
    "error_max_red": float(np.abs(er).max()), "p95_abs_red": float(np.percentile(np.abs(er), 95)),
    "p95_abs_base": float(np.percentile(np.abs(eb_mejor), 95)),
    "reduccion_demora_vs_fijo_%": float(100 * (1 - dem.loc["Red neuronal", "demora media s/veh"] /
                                                 dem.loc["Plan fijo", "demora media s/veh"])),
    "IC95_reduccion_demora_vs_fijo_%": (100 * ic_dem).tolist(),
    "wilcoxon_p_demora_vs_fijo": float(w_dem.pvalue),
    "% escenarios demora red < fijo": float(100 * np.mean(d_red < d_fijo)),
    "reduccion_demora_vs_igual_%": float(100 * (1 - dem.loc["Red neuronal", "demora media s/veh"] /
                                                  dem.loc["Reparto igual", "demora media s/veh"])),
    "hora_pico_17_30": {"veh_eq_h": veh_h, "horas_de_demora_por_hora": horas},
    "brecha_red_vs_webster_demora_%": float(100 * (dem.loc["Red neuronal", "demora media s/veh"] /
                                                     dem.loc["Webster (referencia)", "demora media s/veh"] - 1)),
}
(RAIZ / "reports" / "estadistica_resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False))

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
print(pruebas.round(4).to_string(index=False))
print()
print(dem.round(2))
print()
print(json.dumps(resumen, indent=2, ensure_ascii=False))
