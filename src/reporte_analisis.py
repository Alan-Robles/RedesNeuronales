"""Análisis y figuras del reporte final.

- Curvas de aprendizaje del modelo final (reentrena el ensamble con las mismas semillas).
- Métricas en entrenamiento, validación y prueba; ajuste a Webster (R², Pearson, Spearman, CCC de Lin, recta).
- Pruebas de hipótesis con estadístico y valor p.
- Desempeño por nivel de demanda.
- Extensión de verdes frente al plan fijo y plan recomendado por periodo (uso para la toma de decisiones).

Uso:  .venv/bin/python src/reporte_analisis.py
Salidas: reports/reporte_*.csv, reports/reporte_resumen.json y reports/figuras/reporte/*.png
"""
import contextlib
import io
import json
import os
import runpy
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
FIG = RAIZ / "reports" / "figuras" / "reporte"
FIG.mkdir(parents=True, exist_ok=True)

# Reutiliza el estado de estadistica.py (datos, modelos, predicciones de la tarde)
with contextlib.redirect_stdout(io.StringIO()):
    E = runpy.run_path(str(RAIZ / "src" / "estadistica.py"), run_name="reporte")
datos, test, train = E["datos"], E["test"], E["train"]
COLS_Q, COLS_Y = E["COLS_Q"], E["COLS_Y"]
red, P, Yv = E["red"], E["P"], E["Yv"]
amv = E["aplica_verde_minimo"]
from modelos import Ensamble  # noqa: E402

SEL = E["SEL"]
CFG = {k: (tuple(v) if isinstance(v, list) else v) for k, v in SEL["cfg"].items()}

# ---------------------------------------------------------------- estilo tipo LaTeX
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.6, "lines.linewidth": 1.4, "savefig.dpi": 300,
})
NEGRO, GRIS, AZUL, NARANJA = "#1a1a1a", "#8c8c8c", "#2c5d8f", "#c0602b"


def guarda(f, nombre):
    f.savefig(FIG / nombre, bbox_inches="tight", facecolor="white")
    plt.close(f)


res = {}

# ---------------------------------------------------------------- 1. curvas de aprendizaje
tb = E["con_aumento"](SEL["aumento_sigma_mov"])
ens = Ensamble(semillas=tuple(SEL["semillas"]), **CFG)
with contextlib.redirect_stdout(io.StringIO()):
    ens.fit(tb[COLS_Q].values, tb[COLS_Y].values)
hist = [m.modelo.history.history if hasattr(m.modelo, "history") and m.modelo.history else m.historia
        for m in ens.miembros]
hist = [m.historia for m in ens.miembros]
res["epocas_mejor"] = [int(m.mejor_epoca) for m in ens.miembros]
res["epocas_total"] = [len(h["loss"]) for h in hist]
res["loss_final_train"] = [float(h["loss"][m.mejor_epoca - 1]) for h, m in zip(hist, ens.miembros)]
res["loss_final_val"] = [float(min(h["val_loss"])) for h in hist]

f, ax = plt.subplots(figsize=(6.2, 2.9))
for k, h in enumerate(hist):
    ax.plot(np.arange(1, len(h["loss"]) + 1), h["loss"], color=AZUL, alpha=0.55, lw=1,
            label="Entrenamiento" if k == 0 else None)
    ax.plot(np.arange(1, len(h["val_loss"]) + 1), h["val_loss"], color=NARANJA, alpha=0.75, lw=1, ls="--",
            label="Validación interna (15 %)" if k == 0 else None)
    ax.axvline(ens.miembros[k].mejor_epoca, color=GRIS, lw=0.6, ls=":")
ax.set_yscale("log")
ax.set_xlabel("Época")
ax.set_ylabel(r"MSE (s$^2$)")
ax.legend(frameon=False)
guarda(f, "fig_curvas.png")

# ---------------------------------------------------------------- 2. métricas por conjunto
def metricas(y, p):
    e = p[:, 0] - y[:, 0]
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y[:, 0] - y[:, 0].mean()) ** 2))}


tr_all = tb
cv = SEL["cv"]
tabla = {
    "Entrenamiento (mañana + mediodía, 3,618)": metricas(tr_all[COLS_Y].values, red(tr_all[COLS_Q].values)),
    "Validación cruzada por periodo": {"MAE": cv["MAE amp"], "RMSE": cv["RMSE amp"], "R2": np.nan},
    "Prueba: tarde ampliada (1,809)": metricas(Yv, P["Red neuronal"]),
    "Prueba: tarde, ventanas reales (9)": metricas(Yv[test.real.values], P["Red neuronal"][test.real.values]),
}
pd.DataFrame(tabla).T.to_csv(RAIZ / "reports" / "reporte_metricas_conjuntos.csv")
res["metricas_conjuntos"] = tabla

# ---------------------------------------------------------------- 3. ajuste a Webster
pa, ya = P["Red neuronal"][:, 0], Yv[:, 0]
lr_fit = stats.linregress(ya, pa)
ccc = 2 * np.cov(ya, pa, bias=True)[0, 1] / (ya.var() + pa.var() + (ya.mean() - pa.mean()) ** 2)
res["ajuste_webster"] = {
    "pearson": float(stats.pearsonr(ya, pa).statistic), "spearman": float(stats.spearmanr(ya, pa).statistic),
    "ccc_lin": float(ccc), "pendiente": float(lr_fit.slope), "intercepto": float(lr_fit.intercept),
    "R2": tabla["Prueba: tarde ampliada (1,809)"]["R2"],
    "pct_error_menor_0_5s": float(100 * np.mean(np.abs(pa - ya) < 0.5)),
    "pct_error_menor_1s": float(100 * np.mean(np.abs(pa - ya) < 1.0)),
    "error_rel_medio_pct": float(100 * np.mean(np.abs(pa - ya) / ya)),
}

# ---------------------------------------------------------------- 4. estadística descriptiva de errores
def describe(e):
    a = np.abs(e)
    return {"media": float(e.mean()), "mediana": float(np.median(e)), "de": float(e.std(ddof=1)),
            "MAE": float(a.mean()), "p95_abs": float(np.percentile(a, 95)), "max_abs": float(a.max())}


errores = {k: P[k][:, 0] - ya for k in ["Red neuronal", "Regresión lineal (proporciones)",
                                         "Regresión lineal (flujos)", "Plan fijo"]}
desc = {k: describe(v) for k, v in errores.items()}
pd.DataFrame(desc).T.to_csv(RAIZ / "reports" / "reporte_errores.csv")
res["errores"] = desc

# ---------------------------------------------------------------- 5. pruebas de hipótesis (estadísticos)
er = np.abs(errores["Red neuronal"])
grupo = test.id_ventana.values
idx_v = [np.where(grupo == v)[0] for v in np.unique(grupo)]
pruebas = {}
for k in ["Regresión lineal (proporciones)", "Plan fijo"]:
    eb = np.abs(errores[k])
    w = stats.wilcoxon(er, eb, alternative="less")
    t = stats.ttest_rel(er, eb, alternative="less")
    mv_r = np.array([er[i].mean() for i in idx_v]); mv_b = np.array([eb[i].mean() for i in idx_v])
    wv = stats.wilcoxon(mv_r, mv_b, alternative="less")
    tv = stats.ttest_rel(mv_r, mv_b, alternative="less")
    pruebas[k] = {"W": float(w.statistic), "p_W": float(w.pvalue), "t": float(t.statistic), "p_t": float(t.pvalue),
                  "W_9": float(wv.statistic), "p_W_9": float(wv.pvalue), "t_9": float(tv.statistic), "p_t_9": float(tv.pvalue),
                  "gana_9": int((mv_r < mv_b).sum()),
                  "dif_media_9": float((mv_b - mv_r).mean())}
sh = stats.shapiro(np.array([errores["Red neuronal"][i].mean() for i in idx_v]))
pruebas["shapiro_9_ventanas_p"] = float(sh.pvalue)
res["pruebas"] = pruebas

# ---------------------------------------------------------------- 6. desempeño por nivel de demanda
Y_dem = test["Y"].values
cortes = np.quantile(Y_dem, [1 / 3, 2 / 3])
niv = np.digitize(Y_dem, cortes)
por_dem = []
for n, nombre in enumerate(["Baja", "Media", "Alta"]):
    m = niv == n
    por_dem.append({"Demanda": nombre, "Y (rango)": f"{Y_dem[m].min():.2f}–{Y_dem[m].max():.2f}",
                    "n": int(m.sum()),
                    "MAE red": float(np.abs(errores['Red neuronal'][m]).mean()),
                    "MAE base": float(np.abs(errores['Regresión lineal (proporciones)'][m]).mean()),
                    "MAE fijo": float(np.abs(errores['Plan fijo'][m]).mean())})
pd.DataFrame(por_dem).to_csv(RAIZ / "reports" / "reporte_por_demanda.csv", index=False)
res["por_demanda"] = por_dem

# ---------------------------------------------------------------- 7. extensión de verdes y plan recomendado
S = E["S"]
C, s_carril = S["ciclo"], S["saturacion_por_carril"]
carriles = 2
fijo = P["Plan fijo"][0]
reales = datos[datos.real].reset_index(drop=True)
G = amv(red(reales[COLS_Q].values))
reales = reales.assign(gA_red=G[:, 0], gB_red=G[:, 1])
reales["dA"] = reales.gA_red - fijo[0]          # + : más verde a SO–NE; − : más verde a NO–SE
reales["fase_extendida"] = np.where(reales.dA >= 0, "A (SO–NE)", "B (NO–SE)")
reales["extension_s_ciclo"] = reales.dA.abs()
reales["extension_pct"] = np.where(reales.dA >= 0, reales.dA / fijo[0], -reales.dA / fijo[1]) * 100
reales["verde_extra_s_h"] = reales.extension_s_ciclo * 3600 / C
reales["capacidad_extra_veh_h"] = reales.extension_s_ciclo / C * s_carril * carriles
cols_ext = ["periodo", "inicio", "fin", "g_A", "gA_red", "gB_red", "fase_extendida", "extension_s_ciclo",
            "extension_pct", "verde_extra_s_h", "capacidad_extra_veh_h"]
reales[cols_ext].to_csv(RAIZ / "reports" / "reporte_extension_verdes.csv", index=False)
res["extension"] = {
    "plan_fijo": fijo.tolist(),
    "media_s_ciclo": float(reales.extension_s_ciclo.mean()),
    "max_s_ciclo": float(reales.extension_s_ciclo.max()),
    "media_pct": float(reales.extension_pct.mean()), "max_pct": float(reales.extension_pct.max()),
    "media_verde_extra_s_h": float(reales.verde_extra_s_h.mean()),
    "media_capacidad_extra": float(reales.capacidad_extra_veh_h.mean()),
    "max_capacidad_extra": float(reales.capacidad_extra_veh_h.max()),
    "ventanas_ext_mayor_2s": int((reales.extension_s_ciclo > 2).sum()),
    "error_red_vs_webster_reales": float((reales.gA_red - reales.g_A).abs().mean()),
}
plan = reales.groupby("periodo", sort=False).agg(
    gA=("gA_red", "mean"), gB=("gB_red", "mean"), gA_min=("gA_red", "min"), gA_max=("gA_red", "max"),
    ext_media=("extension_s_ciclo", "mean"), cap_media=("capacidad_extra_veh_h", "mean"))
plan.to_csv(RAIZ / "reports" / "reporte_plan_por_periodo.csv")
res["plan_por_periodo"] = plan.round(2).to_dict(orient="index")
pico = reales.loc[reales.extension_s_ciclo.idxmax(), cols_ext].to_dict()
res["ventana_mayor_extension"] = {k: (v if isinstance(v, str) else float(v)) for k, v in pico.items()}

# ---------------------------------------------------------------- figuras de resultados
# Fig. ajuste: serie de la tarde + dispersión
tr_ = test[test.real].reset_index(drop=True)
f, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"width_ratios": [1.45, 1]})
x = np.arange(len(tr_))
a1.plot(x, tr_.g_A, color=NEGRO, marker="o", ms=4, label="Webster (referencia)")
a1.plot(x, P["Red neuronal"][test.real.values, 0], color=AZUL, marker="s", ms=3.5, ls="--", label="Red neuronal")
a1.plot(x, P["Regresión lineal (proporciones)"][test.real.values, 0], color=NARANJA, lw=1, ls=":",
        label="Regresión lineal (prop.)")
a1.axhline(fijo[0], color=GRIS, lw=1, ls="-.", label="Plan fijo")
a1.set_xticks(x, tr_.inicio, rotation=45)
a1.set_ylabel(r"$g_A$ (s)")
a1.set_xlabel("Inicio de la ventana (tarde)")
a1.legend(frameon=False, fontsize=7.5)
a1.set_title("(a)", loc="left")
a2.scatter(ya, pa, s=3, alpha=0.35, color=AZUL, edgecolors="none")
lim = [ya.min() - 0.5, ya.max() + 0.5]
a2.plot(lim, lim, color=NEGRO, lw=0.9, ls="--", label="$y = x$")
a2.set_xlim(lim); a2.set_ylim(lim)
a2.set_xlabel(r"$g_A$ Webster (s)")
a2.set_ylabel(r"$\hat g_A$ red (s)")
a2.text(0.04, 0.93, rf"$R^2={res['ajuste_webster']['R2']:.3f}$" + "\n"
        + rf"$\rho_c={res['ajuste_webster']['ccc_lin']:.3f}$", transform=a2.transAxes, va="top", fontsize=8.5)
a2.set_title("(b)", loc="left")
f.tight_layout()
guarda(f, "fig_ajuste_webster.png")

# Fig. experimentos
pasos = ["E2: ReLU,\n12 flujos", "A: propor-\nciones", "B: tanh", "D: aumento\n$\\sigma=0.30$", "E: ensamble\n×5"]
v = [1.40, 0.56, 0.26, 0.22, 0.18]
f, ax = plt.subplots(figsize=(5.6, 2.6))
b = ax.bar(pasos, v, color=[GRIS] * 4 + [AZUL], width=0.55)
for r_, val in zip(b, v):
    ax.text(r_.get_x() + r_.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", fontsize=9)
ax.axhline(0.46, color=NARANJA, ls="--", lw=1)
ax.text(4.3, 0.49, "Mejor modelo base (0.46 s)", ha="right", color=NARANJA, fontsize=8.5)
ax.set_ylabel("RMSE de validación (s)")
ax.set_ylim(0, 1.6)
guarda(f, "fig_experimentos.png")

# Fig. errores + reducción con IC
pr = pd.read_csv(RAIZ / "reports" / "estadistica_pruebas.csv")
f, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
bins = np.linspace(-2.2, 2.2, 60)
a1.hist(errores["Regresión lineal (proporciones)"], bins=bins, color=NARANJA, alpha=0.55, label="Regresión lineal (prop.)")
a1.hist(errores["Red neuronal"], bins=bins, color=AZUL, alpha=0.75, label="Red neuronal")
a1.axvline(0, color=NEGRO, lw=0.8)
a1.set_xlabel(r"Error en $g_A$ (s)")
a1.set_ylabel("Frecuencia")
a1.legend(frameon=False, fontsize=7.5, loc="upper left")
a1.set_title("(a)", loc="left")
nombres = [c.replace("Red vs ", "") for c in pr["comparación"]]
red_pct = pr["reducción RMSE %"].values
ic = np.array([[float(t) for t in s.strip("[]").split(",")] for s in pr["IC95 reducción % (bootstrap por ventana)"]])
yy = np.arange(len(nombres))[::-1]
a2.barh(yy, red_pct, color=[GRIS] * 4 + [AZUL], height=0.55)
a2.errorbar(red_pct, yy, xerr=[red_pct - ic[:, 0], ic[:, 1] - red_pct], fmt="none", ecolor=NEGRO, capsize=3, lw=1)
a2.set_yticks(yy, [n.replace("Regresión lineal", "Reg. lineal") for n in nombres], fontsize=8)
a2.set_xlim(0, 105)
a2.set_xlabel("Reducción del RMSE (%) e IC 95 %")
a2.set_title("(b)", loc="left")
f.tight_layout()
guarda(f, "fig_errores.png")

# Fig. extensión de verdes a lo largo del día
f, ax = plt.subplots(figsize=(6.6, 2.7))
colores = {"mañana": "#4d4d4d", "mediodia": GRIS, "tarde": AZUL}
etiquetas = {"mañana": "Mañana", "mediodia": "Mediodía", "tarde": "Tarde (prueba)"}
pos, ticks, labs = 0, [], []
for per in ["mañana", "mediodia", "tarde"]:
    d = reales[reales.periodo == per]
    xs = np.arange(pos, pos + len(d))
    ax.bar(xs, d.dA, color=colores[per], width=0.75, label=etiquetas[per])
    ticks += list(xs[::2]); labs += list(d.inicio.values[::2])
    pos += len(d) + 1
ax.axhline(0, color=NEGRO, lw=0.8)
ax.set_xticks(ticks, labs, rotation=60, fontsize=7.5)
ax.set_ylabel(r"$\hat g_A - g_A^{\mathrm{fijo}}$ (s/ciclo)")
ax.text(0.005, 0.97, "más verde a SO–NE (fase A)", transform=ax.transAxes, fontsize=8, va="top")
ax.text(0.005, 0.03, "más verde a NO–SE (fase B)", transform=ax.transAxes, fontsize=8, va="bottom")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3)
guarda(f, "fig_extension.png")

(RAIZ / "reports" / "reporte_resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
