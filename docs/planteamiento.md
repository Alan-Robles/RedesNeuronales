# Planteamiento del proyecto — Reto SEMEX (TC2035)

> Documento vivo. Registra las decisiones tomadas antes de programar y las que siguen abiertas.
> Última actualización: 2026-11-29.

## 1. Pregunta

¿Puede una MLP aprender, a partir de los volúmenes vehiculares de una intersección, la distribución de verde
(splits) que recomienda un procedimiento de referencia, y hacerlo mejor que un modelo base sencillo
en periodos del día que no vio al entrenar?

## 2. Escenario de estudio

**Intersección principal: Int. 02 — Fernando García Roel × Junco de la Vega.**

Revisamos los 6 croquis del estudio de volúmenes:

| Int. | Geometría | ¿Sirve como caso principal? |
|---|---|---|
| 01 | Glorieta de 4 accesos | No: Webster no aplica directo a una glorieta |
| **02** | **Cruce de 4 accesos, 12 movimientos (izq/frente/der por acceso)** | **Sí: el caso más limpio para un plan de 2 fases** |
| 03 | Cruce de 4 accesos dominado por una arteria (1048 veh. en un solo movimiento) | Alternativa / prueba de generalización |
| 04 | Cruce de 5 ramas | Complejo |
| 05 | Arteria con incorporaciones (forma de T) | No |
| 06 | Glorieta grande con 5 ramas | No |

Datos disponibles para Int. 02: 3 periodos (mañana 07–10, mediodía 12–15, tarde 17–20),
conteos cada 15 min por movimiento y por tipo de vehículo (A autos, B autobuses, C camiones, motos, bici).
El estudio no trae fechas reales (`FECHA = 00:00`), número de carriles ni el plan semafórico actual.

## 3. Origen de las etiquetas: método de Webster (opción B del documento)

Los Excel sólo contienen entradas (volúmenes). La etiqueta (split de cada fase) se construye con
el método de Webster, un procedimiento estándar de ingeniería de tránsito:

1. **Volumen equivalente** por movimiento: `q = A + e_B·B + e_C·C + e_M·M` (veh-eq/h), con factores
   de equivalencia supuestos (p. ej. `e_B = e_C = 2.0`, `e_M = 0.5`) — *a confirmar*.
2. **Agrupar movimientos en fases** (supuesto inicial: 2 fases, Fernando García Roel vs Junco de la Vega).
3. **Relación de flujo** de cada fase: `y_i = max(q_grupo / s_grupo)` sobre los grupos de carriles que se mueven en la fase.
   `Y = Σ y_i` (si `Y ≥ 1` la intersección está saturada: se marca y se trata aparte).
4. **Tiempo perdido** `L = n · l` (p. ej. 4 s por fase).
5. **Ciclo**: fijo `C = 90 s` (valor del documento del reto) como caso principal.
   Variante: ciclo óptimo `C0 = (1.5·L + 5) / (1 − Y)` acotado a [60, 150] s.
6. **Verde efectivo**: `g_i = (C − L) · y_i / Y`; split `= g_i / C`.
7. **Restricciones**: `g_i ≥ g_min` (p. ej. 10 s); `Σ g_i + L = C`.

> Resultado del E1: con ciclo fijo y el mismo número de carriles en todos los accesos, los verdes **no dependen**
> de los carriles ni de `s` (se cancelan en `y_i / Y`). Sólo cambian si los accesos tienen distinto número de carriles
> o hay fases protegidas. El ciclo óptimo `C0` sí depende de esos supuestos (con 2 carriles queda siempre en 60 s),
> por eso no se usa como etiqueta por ahora.

> Limitación declarada: la red aprende a **imitar a Webster**. El valor del proyecto es mostrar que
> lo aprende desde los datos (sin conocer la fórmula), cuantificar el error y compararlo con modelos base.
> Si SEMEX entrega los tiempos programados reales, se usan para validar.

## 4. Unidad de registro y dataset

- **Registro** = ventana móvil de 1 h que avanza cada 15 min → 9 ventanas por periodo, 27 en total.
- **Entradas (X)**: flujo equivalente de los 12 movimientos (veh-eq/h). El periodo NO es entrada: la tarde (test) nunca aparece en train.
- **Salidas (Y)**: split (o verde en segundos) por fase.
- 27 registros reales son muy pocos → **aumento de datos**: perturbar los volúmenes de cada ventana
  (ruido multiplicativo o Poisson), recalcular la etiqueta con Webster. Los registros reales se guardan
  intactos para la evaluación.

## 5. Partición (respeta el tiempo)

- Principal: **entrenar con mañana + mediodía, probar con tarde** (el periodo no visto de la demo).
- Selección de modelos: validación cruzada dentro de train dejando fuera un periodo (mañana ↔ mediodía, 2 pliegues).
  No se mezclan ventanas al azar porque las de un mismo periodo se traslapan 45 min.
- Los aumentos derivados de una ventana van **en el mismo conjunto que su ventana original** (sin fuga de información).
- Min-Max ajustado sólo con entrenamiento (igual que en la Tarea 1).

## 6. Modelos

| Modelo | Descripción |
|---|---|
| Base 1 | Reparto fijo (igual para todas las fases) |
| Base 2 | Reparto proporcional al volumen total de cada fase |
| Base 3 | Regresión lineal (scikit-learn) |
| **MLP** | Capas ocultas ReLU; salida **softmax × (C − L)** → la suma de verdes cumple el ciclo por construcción |
| Extensión | K-means / SOM para agrupar escenarios; Conv1D o LSTM sobre la secuencia de 15 min |

Pérdida: MSE sobre los verdes (s). Optimizador: Adam. Early stopping con validación.

## 7. Evaluación

- **MAE y RMSE en segundos**, global, por fase y por periodo.
- **% de predicciones que cumplen** `g_min`, suma del ciclo y máximos.
- Comparación MLP vs modelos base sobre el mismo conjunto de prueba.
- Demo: predecir la tarde (no vista) y mostrar verdes predichos vs Webster vs modelo base.

## 8. Supuestos a confirmar con el profesor / SEMEX

1. Configuración de fases de Int. 02 (¿2 fases? ¿hay vuelta izquierda protegida?).
2. Ciclo actual, amarillo, todo rojo y verdes mínimos.
3. Número de carriles por acceso y flujo de saturación (por defecto 1800 veh-eq/h/carril).
4. Factores de equivalencia de vehículos pesados.
5. Aceptación de Webster como fuente de etiquetas.

## 9. Plan por entregables

| Entregable | Contenido |
|---|---|
| E1 | Escenario, diccionario de variables, lectura de datos, etiquetas Webster, EDA |
| E2 | Modelos base y primera MLP |
| E3 | Experimentos (arquitecturas, lr, regularización), agrupamiento, Conv1D/LSTM opcional |
| E4 | Notebook final, restricciones, demo con periodo no visto, presentación |

## 10. Bitácora de resultados

**E2 (validación cruzada por periodo, test sin tocar):** regresión lineal MAE 0.90 s / RMSE 1.30 s; primera MLP 12-16-8-2
MAE 0.89 s / RMSE 1.43 s. La MLP es mejor entrenando con mediodía (0.50 s) y peor e inestable entrenando con mañana
(1.29 ± 0.67 s): ajusta bien dentro del periodo pero extrapola mal a mezclas de tráfico que no vio. Hoy ganaría la lineal;
el E3 ataca la generalización (entradas por proporciones, regularización, aumento más amplio, ensambles).

**E3 (validación cruzada, test sin tocar):** las entradas como proporciones por acceso bajan el RMSE de la lineal de 1.30 a 0.48 s.
En la MLP, `tanh` en lugar de ReLU estabiliza la red (0.56 → 0.26 s), el aumento σ = 0.30 mejora el peor pliegue y el ensamble de 5 semillas llega a 0.18 s.
Regularización (L2, dropout) y reducción de lr no ayudaron. K-means (k = 2) separa un patrón "SO dominante" (mañana) de uno "ejes equilibrados" (mediodía).

**E4 (prueba final, tarde):** ensamble MAE 0.13 s / RMSE 0.20 s contra 0.41 / 0.50 s del mejor modelo base (−60 % RMSE); 8 de 9 ventanas reales mejor.
Restricciones al 100 % en la prueba; en escenarios extremos el verde mínimo requiere posprocesamiento (la red sola cumple 37 %).
