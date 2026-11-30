"""Lectura de los estudios de volúmenes de SEMEX (un Excel por intersección y periodo)."""
from pathlib import Path
import pandas as pd

# Columnas 2..15 de cada hoja de movimiento (fila 7 del Excel)
CLASES = ["autos", "camionetas", "btr", "bus", "bici",
          "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "motos"]
PERIODOS = ["mañana", "mediodia", "tarde"]


def archivo(carpeta_raw, interseccion, periodo):
    """Ruta del Excel de una intersección ('02') y un periodo ('mañana')."""
    carpeta = next(Path(carpeta_raw).glob(f"Int. {interseccion} *"))
    # Los nombres pueden venir con 'ñ' compuesta o descompuesta (macOS): se compara normalizado
    import unicodedata
    norm = lambda s: unicodedata.normalize("NFC", s)
    for f in carpeta.glob("*.xlsx"):
        if norm(f.stem) == norm(f"Int. {interseccion} {periodo}"):
            return f
    raise FileNotFoundError(f"No existe Int. {interseccion} {periodo} en {carpeta}")


def leer_movimiento(excel, hoja):
    """Tabla limpia de conteos de 15 min de un movimiento (una fila por intervalo)."""
    d = pd.read_excel(excel, sheet_name=hoja, header=None)
    t = d.iloc[9:23, 0:17].copy()
    t.columns = ["inicio", "fin"] + CLASES + ["total"]
    t = t.dropna(subset=["inicio"])                       # quita las filas separadoras
    t[CLASES + ["total"]] = t[CLASES + ["total"]].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    t["inicio"] = t["inicio"].astype(str).str[:5]
    t["fin"] = t["fin"].astype(str).str[:5]
    t.insert(0, "movimiento", int(hoja))
    return t.reset_index(drop=True)


def leer_estudio(ruta, periodo):
    """Todos los movimientos de un Excel en formato largo + totales de la hoja 'Vol. Dir.'."""
    excel = pd.ExcelFile(ruta)
    hojas = [h for h in excel.sheet_names if h.isdigit()]
    conteos = pd.concat([leer_movimiento(excel, h) for h in hojas], ignore_index=True)
    conteos.insert(0, "periodo", periodo)
    vd = pd.read_excel(excel, sheet_name="Vol. Dir.", header=None).iloc[9:, [0, 13]]
    vd.columns = ["movimiento", "total_hmd"]
    vd = vd.apply(pd.to_numeric, errors="coerce").dropna().astype(int)
    vd = vd[vd["movimiento"].isin(conteos["movimiento"].unique())]
    hmd = pd.read_excel(excel, sheet_name="Vol. Dir.", header=None).iloc[4, [4, 7]].astype(str).str[:5].tolist()
    return conteos, vd.assign(periodo=periodo, hmd_inicio=hmd[0], hmd_fin=hmd[1])


def leer_interseccion(carpeta_raw, interseccion):
    """Conteos de los tres periodos y verificación contra la hora de máxima demanda."""
    cs, vs = [], []
    for p in PERIODOS:
        c, v = leer_estudio(archivo(carpeta_raw, interseccion, p), p)
        cs.append(c); vs.append(v)
    return pd.concat(cs, ignore_index=True), pd.concat(vs, ignore_index=True)
