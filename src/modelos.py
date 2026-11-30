"""Modelos base, MLP y métricas para predecir los verdes (g_A, g_B) de Int. 02.

Todos los modelos siguen la misma interfaz: .fit(X, Y) y .predict(X) -> matriz (n, 2) en segundos.
X son los 12 flujos q1..q12 (veh-eq/h); Y son los verdes g_A, g_B (s).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

from webster import SUPUESTOS, MOVIMIENTOS_INT02

COLS_Q = [f"q{i}" for i in range(1, 13)]
COLS_Y = ["g_A", "g_B"]
VERDE_UTIL = SUPUESTOS["ciclo"] - len(SUPUESTOS["fases"]) * SUPUESTOS["perdido_por_fase"]   # 82 s


# ---------------------------------------------------------------------------
# Modelos base
# ---------------------------------------------------------------------------
class RepartoIgual:
    """Base 1a: mismo verde para todas las fases (C - L) / n."""
    nombre = "Base 1a · reparto igual"

    def fit(self, X, Y):
        self.n = Y.shape[1]
        return self

    def predict(self, X):
        return np.full((len(X), self.n), VERDE_UTIL / self.n)


class RepartoFijo:
    """Base 1b: plan fijo = promedio de los verdes de entrenamiento (un plan para todo el día)."""
    nombre = "Base 1b · plan fijo (media de train)"

    def fit(self, X, Y):
        self.media = np.asarray(Y, float).mean(axis=0)
        return self

    def predict(self, X):
        return np.tile(self.media, (len(X), 1))


class RepartoProporcional:
    """Base 2: verde proporcional al volumen TOTAL de cada fase (regla heurística sin aprendizaje)."""
    nombre = "Base 2 · proporcional al volumen"

    def __init__(self, movimientos=MOVIMIENTOS_INT02, fases=None):
        fases = fases or SUPUESTOS["fases"]
        acc = movimientos["acceso"].to_numpy()
        self.mascaras = [np.isin(acc, accs) for accs in fases.values()]

    def fit(self, X, Y):
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        vol = np.column_stack([X[:, m].sum(axis=1) for m in self.mascaras])
        return VERDE_UTIL * vol / vol.sum(axis=1, keepdims=True)


class RegresionLineal:
    """Base 3: regresión lineal multivariable sobre los 12 flujos escalados (una salida por fase, independientes)."""
    nombre = "Base 3 · regresión lineal"

    def fit(self, X, Y):
        self.esc = MinMaxScaler().fit(X)
        self.m = LinearRegression().fit(self.esc.transform(X), Y)
        return self

    def predict(self, X):
        return self.m.predict(self.esc.transform(X))


# ---------------------------------------------------------------------------
# MLP (Keras)
# ---------------------------------------------------------------------------
def construye_mlp(n_entradas=12, ocultas=(16, 8), activacion="relu", n_fases=2, lr=1e-3,
                  verde_util=VERDE_UTIL):
    """MLP con salida softmax × verde útil: los verdes siempre suman C - L."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    entrada = keras.Input(shape=(n_entradas,), name="flujos_escalados")
    h = entrada
    for k, n in enumerate(ocultas, 1):
        h = layers.Dense(n, activation=activacion, name=f"oculta_{k}")(h)
    proporciones = layers.Dense(n_fases, activation="softmax", name="proporcion_verde")(h)
    verdes = layers.Rescaling(verde_util, name="verdes_s")(proporciones)
    modelo = keras.Model(entrada, verdes, name="mlp_splits")
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse",
                   metrics=[keras.metrics.MeanAbsoluteError(name="mae")])
    return modelo


class MLP:
    """Envoltura: escala con Min-Max (ajustado sólo con el X de fit), entrena con early stopping."""

    def __init__(self, ocultas=(16, 8), activacion="relu", lr=1e-3, epocas=400, lote=64,
                 paciencia=30, frac_parada=0.15, semilla=2035, nombre=None):
        self.ocultas, self.activacion, self.lr = ocultas, activacion, lr
        self.epocas, self.lote, self.paciencia, self.frac_parada = epocas, lote, paciencia, frac_parada
        self.semilla = semilla
        self.nombre = nombre or f"MLP 12-{'-'.join(map(str, ocultas))}-2 ({activacion}, softmax)"

    def fit(self, X, Y):
        import tensorflow as tf
        from tensorflow import keras
        keras.utils.set_random_seed(self.semilla)
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        self.esc = MinMaxScaler().fit(X)
        Xe = self.esc.transform(X)
        # Validación interna sólo para decidir cuándo parar (no se usa para reportar métricas)
        rng = np.random.default_rng(self.semilla)
        idx = rng.permutation(len(Xe)); corte = int(len(Xe) * (1 - self.frac_parada))
        tr, va = idx[:corte], idx[corte:]
        self.modelo = construye_mlp(X.shape[1], self.ocultas, self.activacion, Y.shape[1], self.lr)
        parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.paciencia,
                                               restore_best_weights=True)
        self.historia = self.modelo.fit(Xe[tr], Y[tr], validation_data=(Xe[va], Y[va]),
                                        epochs=self.epocas, batch_size=self.lote,
                                        callbacks=[parada], verbose=0).history
        self.mejor_epoca = int(np.argmin(self.historia["val_loss"]) + 1)
        return self

    def predict(self, X):
        return self.modelo.predict(self.esc.transform(np.asarray(X, float)), verbose=0)


# ---------------------------------------------------------------------------
# Métricas y restricciones
# ---------------------------------------------------------------------------
def metricas(Y_real, Y_pred, fases=("A", "B")):
    Y_real = np.asarray(Y_real, float); Y_pred = np.asarray(Y_pred, float)
    err = Y_pred - Y_real
    out = {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean())}
    for j, f in enumerate(fases):
        out[f"MAE_{f}"] = np.abs(err[:, j]).mean()
        out[f"RMSE_{f}"] = np.sqrt((err[:, j] ** 2).mean())
    return out


def cumple_restricciones(Y_pred, tol=0.5):
    """% de predicciones con verde >= mínimo en todas las fases y suma = C - L (± tol s)."""
    Y_pred = np.asarray(Y_pred, float)
    minimo = (Y_pred >= SUPUESTOS["verde_min"] - 1e-9).all(axis=1)
    suma = np.abs(Y_pred.sum(axis=1) - VERDE_UTIL) <= tol
    return {"% verde mín": 100 * minimo.mean(), "% suma = C−L": 100 * suma.mean(),
            "% cumple todo": 100 * (minimo & suma).mean()}
