# RedesNeuronales — Reto SEMEX (TC2035)

Predicción de splits (tiempos de verde) para una intersección semaforizada con una red neuronal MLP.
Etiquetas de referencia construidas con el método de Webster a partir de conteos reales de SEMEX.

Ver el planteamiento completo y las decisiones en [`docs/planteamiento.md`](docs/planteamiento.md).

## Estructura

```
data/raw/         Conteos originales de SEMEX (6 intersecciones × 3 periodos) y croquis
data/processed/   Datasets generados (ventanas, etiquetas Webster, aumentos)
src/              Código reutilizable (lectura de Excel, Webster, métricas, restricciones)
notebooks/        Un notebook por entregable (E1–E4)
reports/          Figuras y presentación
docs/             Planteamiento y decisiones
```

## Entorno

Python 3, NumPy, Pandas, Matplotlib, scikit-learn, TensorFlow/Keras. Los notebooks deben correr en Google Colab.

Entorno local (TensorFlow no carga con el Python del sistema en macOS; usar Python 3.12):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt ipykernel
```

## Entregables

| | Notebook | Contenido |
|---|---|---|
| E1 | `notebooks/E1_definicion_y_dataset.ipynb` | Escenario, validación de datos, etiquetas Webster, aumento, partición |
| E2 | `notebooks/E2_modelo_base_y_mlp.ipynb` | Modelos base, primera MLP, validación cruzada por periodo |
