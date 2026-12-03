"""Gráficas de la presentación final (valores de reports/estadistica_*.csv y e3). Uso: .venv/bin/python src/figuras_presentacion.py"""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R=Path(__file__).resolve().parents[1]
OUT=R/"reports/figuras/presentacion"
NAVY="#2E4057"; BLUE="#5B7DB1"; GRAY="#A9B4C2"; INK="#2E3440"; MUTED="#6B7380"
plt.rcParams.update({"font.family":"Helvetica","font.size":15,"axes.spines.top":False,"axes.spines.right":False,
 "axes.edgecolor":"#C9CED6","axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED,"text.color":INK})
def save(f,n): f.savefig(OUT/n,dpi=200,bbox_inches="tight",transparent=True); plt.close(f)

# 1. progresión de la experimentación
pasos=["E2\nReLU + flujos","A\nproporciones","B\ntanh","D\nmás aumento","E\nensamble ×5"]
v=[1.40,0.56,0.26,0.22,0.18]
f,ax=plt.subplots(figsize=(11,5.2))
cols=[GRAY,GRAY,GRAY,GRAY,NAVY]
b=ax.bar(pasos,v,color=cols,width=0.6)
for r,x in zip(b,v): ax.text(r.get_x()+r.get_width()/2,x+0.03,f"{x:.2f} s",ha="center",va="bottom",fontsize=16,color=INK,fontweight="bold" if x==0.18 else "normal")
ax.axhline(0.46,ls="--",lw=2,color=BLUE); ax.text(4.45,0.49,"mejor modelo base: 0.46 s",ha="right",va="bottom",color=BLUE,fontsize=14)
ax.set_ylabel("RMSE de validación cruzada (s)"); ax.set_ylim(0,1.6); ax.grid(axis="y",alpha=.25); ax.set_axisbelow(True)
save(f,"progresion_rmse.png")

# 2. reducción del error con IC 95 %
rows=[("Regresión lineal (proporciones)",59.7,48.1,70.4),("Regresión lineal (flujos)",86.5,83.1,88.7),
      ("Proporcional al volumen",90.7,88.1,93.4),("Plan fijo",96.0,95.1,96.9),("Reparto igual",98.6,97.9,99.1)]
f,ax=plt.subplots(figsize=(11,5))
y=range(len(rows))
ax.barh(y,[r[1] for r in rows],color=[NAVY]+[GRAY]*4,height=0.55)
ax.errorbar([r[1] for r in rows],y,xerr=[[r[1]-r[2] for r in rows],[r[3]-r[1] for r in rows]],fmt="none",ecolor=INK,capsize=6,lw=2)
for i,r in enumerate(rows): ax.text(r[3]+1.5,i,f"{r[1]:.0f} %  [{r[2]:.0f}–{r[3]:.0f}]",va="center",fontsize=15)
ax.set_yticks(list(y)); ax.set_yticklabels(["vs "+r[0] for r in rows]); ax.set_xlim(0,122); ax.set_xticks([0,25,50,75,100])
ax.set_xlabel("Reducción del RMSE de la red frente a cada modelo (%), IC 95 % por bootstrap"); ax.grid(axis="x",alpha=.25); ax.set_axisbelow(True)
save(f,"reduccion_ic95.png")

# 3. beneficio en demora según crecimiento de la demanda
dem=["Demanda actual","+30 %","+50 %","+70 %"]; red=[1.6,1.9,10.1,15.0]
f,ax=plt.subplots(figsize=(10,5))
b=ax.bar(dem,red,color=[GRAY,GRAY,NAVY,NAVY],width=0.6)
for r,x in zip(b,red): ax.text(r.get_x()+r.get_width()/2,x+0.3,f"−{x:.1f} %",ha="center",va="bottom",fontsize=17,fontweight="bold")
ax.set_ylabel("Menos demora por vehículo vs plan fijo (%)"); ax.set_ylim(0,18); ax.grid(axis="y",alpha=.25); ax.set_axisbelow(True)
ax.set_xlabel("Escenarios de la tarde con la demanda escalada")
save(f,"demora_vs_demanda.png")
print("ok")
