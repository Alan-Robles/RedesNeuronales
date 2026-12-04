# RedesNeuronales - Reto SEMEX (TC2035)

Predicción del reparto de tiempos de verde (splits) en una intersección semaforizada con un ensamble de perceptrones multicapa.
Las etiquetas de referencia se construyen con el método de Webster a partir de los aforos reales de SEMEX
(intersección 02: Fernando García Roel × Junco de la Vega).

**Equipo 2 · TC2035 Diseño de Redes Neuronales y Aprendizaje Profundo**

- Valeria González (A00842141)
- Andrea Mestizo (A01735773)
- Isaac Montaño (A00841681)
- Alan Alejandro Robles Gracia (A00841816)

## Entrega final

| Material | Ubicación |
|---|---|
| Reporte final (PDF, 12 páginas) | [`entrega/TC2035_Equipo02_ReporteFinal_SEMEX.pdf`](entrega/TC2035_Equipo02_ReporteFinal_SEMEX.pdf) |
| Presentación final | https://canva.link/qlqyo6gdgsmydy3 |
| Notebooks (E1–E4) | [`notebooks/`](notebooks/) |
| Modelo final entrenado | [`models/int02_final/`](models/int02_final/) |
| Análisis adicionales del reporte | [`src/reporte_analisis.py`](src/reporte_analisis.py) y [`src/estadistica.py`](src/estadistica.py) |

## Estructura del repositorio

```
entrega/          Reporte final en PDF
notebooks/        Un notebook por entregable (E1–E4), ya ejecutados
src/              Código reutilizable
  datos.py                lectura de los Excel de SEMEX
  webster.py              vehículos equivalentes, ventanas horarias y etiquetas de Webster
  aumento.py              escenarios sintéticos (ruido log-normal)
  modelos.py              modelos base, MLP, ensamble, métricas y restricciones
  estadistica.py          pruebas estadísticas (Wilcoxon, bootstrap por bloques) y demora estimada
  reporte_analisis.py     curvas de aprendizaje, ajuste a Webster, extensión de verdes y figuras del reporte
  figuras_presentacion.py gráficas de la presentación
data/raw/         Conteos originales de SEMEX (6 intersecciones × 3 periodos) y croquis
data/processed/   Datasets generados (ventanas reales, etiquetas, escenarios aumentados)
models/           Modelo final (5 redes .keras + escalador en meta.json)
reports/          Resultados en CSV/JSON y figuras
  figuras/                figuras de los notebooks
  figuras/reporte/        figuras del reporte final
  figuras/presentacion/   figuras de la presentación
docs/             Planteamiento, supuestos y bitácora de decisiones
```

## Entregables parciales

| | Notebook | Contenido |
|---|---|---|
| E1 | `notebooks/E1_definicion_y_dataset.ipynb` | Escenario, validación de datos, etiquetas de Webster, aumento de datos y partición |
| E2 | `notebooks/E2_modelo_base_y_mlp.ipynb` | Modelos base, primera MLP y validación cruzada por periodo |
| E3 | `notebooks/E3_experimentacion.ipynb` | Representación de entrada, arquitectura, regularización, aumento, ensamble y K-means |
| E4 | `notebooks/E4_solucion_final.ipynb` | Evaluación final en la tarde, restricciones y demostración con el modelo guardado |

El planteamiento completo y las decisiones están en [`docs/planteamiento.md`](docs/planteamiento.md).

## Resultado principal

En la tarde, un periodo que no se usó para entrenar ni para elegir el modelo, el ensamble de 5 MLP 4-16-8-2
(tanh, entradas como proporciones por acceso, salida softmax × 82 s) reproduce los verdes de Webster con
**MAE 0.13 s, RMSE 0.20 s y R² 0.998**. Reduce el RMSE un 60 % frente al mejor modelo base (regresión lineal con proporciones)
y un 96 % frente a un plan fijo; las diferencias son significativas (Wilcoxon, p < 0.001; 9 de 9 ventanas, p = 0.002).
Frente al plan fijo, recomienda extender el verde de la fase más cargada 3.3 s por ciclo en promedio (hasta 6.2 s).

Es un prototipo académico: imita una regla de ingeniería con supuestos y no debe usarse para controlar semáforos reales
sin validarlo con SEMEX y en simulación.

## Cómo reproducir

Los notebooks corren en Google Colab. Para correrlos localmente se necesita Python 3.12
(TensorFlow no carga con el Python del sistema en macOS):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt ipykernel
.venv/bin/python -m ipykernel install --prefix .venv --name semex-venv
```

Después, abrir los notebooks con el kernel `semex-venv`. Los análisis del reporte se regeneran con:

```bash
.venv/bin/python src/estadistica.py
.venv/bin/python src/reporte_analisis.py
```
