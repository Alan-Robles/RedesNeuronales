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

_ACCESOS = list(dict.fromkeys(MOVIMIENTOS_INT02["acceso"]))
_MASC_ACC = [(MOVIMIENTOS_INT02["acceso"] == a).to_numpy() for a in _ACCESOS]
REPRESENTACIONES = {
    "flujos": "12 flujos por movimiento (veh-eq/h)",
    "accesos": "4 flujos por acceso (veh-eq/h)",
    "prop_mov": "12 proporciones por movimiento (q_i / total)",
    "prop_acc": "4 proporciones por acceso (q_acceso / total)",
}


def transforma(X, tipo="flujos"):
    """Convierte la matriz de 12 flujos en la representación de entrada elegida."""
    X = np.asarray(X, float)
    if tipo == "flujos":
        return X
    acc = np.column_stack([X[:, m].sum(axis=1) for m in _MASC_ACC])
    if tipo == "accesos":
        return acc
    total = X.sum(axis=1, keepdims=True)
    if tipo == "prop_mov":
        return X / total
    if tipo == "prop_acc":
        return acc / total
    raise ValueError(tipo)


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
    """Base 3: regresión lineal multivariable sobre las entradas escaladas (una salida por fase, independientes)."""

    def __init__(self, entrada="flujos"):
        self.entrada = entrada
        self.nombre = "Base 3 · regresión lineal" + ("" if entrada == "flujos" else f" [{entrada}]")

    def fit(self, X, Y):
        Z = transforma(X, self.entrada)
        self.esc = MinMaxScaler().fit(Z)
        self.m = LinearRegression().fit(self.esc.transform(Z), Y)
        return self

    def predict(self, X):
        return self.m.predict(self.esc.transform(transforma(X, self.entrada)))


# ---------------------------------------------------------------------------
# MLP (Keras)
# ---------------------------------------------------------------------------
def construye_mlp(n_entradas=12, ocultas=(16, 8), activacion="relu", n_fases=2, lr=1e-3,
                  verde_util=VERDE_UTIL, l2=0.0, dropout=0.0):
    """MLP con salida softmax × verde útil: los verdes siempre suman C - L."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    entrada = keras.Input(shape=(n_entradas,), name="flujos_escalados")
    h = entrada
    for k, n in enumerate(ocultas, 1):
        reg = keras.regularizers.L2(l2) if l2 else None
        h = layers.Dense(n, activation=activacion, kernel_regularizer=reg, name=f"oculta_{k}")(h)
        if dropout:
            h = layers.Dropout(dropout, name=f"dropout_{k}")(h)
    proporciones = layers.Dense(n_fases, activation="softmax", name="proporcion_verde")(h)
    verdes = layers.Rescaling(verde_util, name="verdes_s")(proporciones)
    modelo = keras.Model(entrada, verdes, name="mlp_splits")
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse",
                   metrics=[keras.metrics.MeanAbsoluteError(name="mae")])
    return modelo


class MLP:
    """Envoltura: escala con Min-Max (ajustado sólo con el X de fit), entrena con early stopping."""

    def __init__(self, ocultas=(16, 8), activacion="relu", lr=1e-3, epocas=400, lote=64,
                 paciencia=30, frac_parada=0.15, semilla=2035, nombre=None,
                 entrada="flujos", l2=0.0, dropout=0.0, reduce_lr=False):
        self.ocultas, self.activacion, self.lr = ocultas, activacion, lr
        self.epocas, self.lote, self.paciencia, self.frac_parada = epocas, lote, paciencia, frac_parada
        self.semilla, self.entrada, self.l2, self.dropout, self.reduce_lr = semilla, entrada, l2, dropout, reduce_lr
        n_in = {"flujos": 12, "accesos": 4, "prop_mov": 12, "prop_acc": 4}[entrada]
        extra = "".join([f", L2={l2}" if l2 else "", f", dropout={dropout}" if dropout else "",
                         ", lr↓" if reduce_lr else "", "" if entrada == "flujos" else f" [{entrada}]"])
        self.nombre = nombre or f"MLP {n_in}-{'-'.join(map(str, ocultas))}-2 ({activacion}{extra})"

    def fit(self, X, Y):
        import tensorflow as tf
        from tensorflow import keras
        keras.utils.set_random_seed(self.semilla)
        X = transforma(X, self.entrada); Y = np.asarray(Y, float)
        self.esc = MinMaxScaler().fit(X)
        Xe = self.esc.transform(X)
        # Validación interna sólo para decidir cuándo parar (no se usa para reportar métricas)
        rng = np.random.default_rng(self.semilla)
        idx = rng.permutation(len(Xe)); corte = int(len(Xe) * (1 - self.frac_parada))
        tr, va = idx[:corte], idx[corte:]
        self.modelo = construye_mlp(X.shape[1], self.ocultas, self.activacion, Y.shape[1], self.lr,
                                    l2=self.l2, dropout=self.dropout)
        parada = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.paciencia,
                                                restore_best_weights=True)]
        if self.reduce_lr:
            parada.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                            patience=max(5, self.paciencia // 3), min_lr=1e-5))
        self.historia = self.modelo.fit(Xe[tr], Y[tr], validation_data=(Xe[va], Y[va]),
                                        epochs=self.epocas, batch_size=self.lote,
                                        callbacks=parada, verbose=0).history
        self.mejor_epoca = int(np.argmin(self.historia["val_loss"]) + 1)
        return self

    def predict(self, X):
        return self.modelo.predict(self.esc.transform(transforma(X, self.entrada)), verbose=0)


class Ensamble:
    """Promedio de varias MLP idénticas con distinta semilla (reduce la varianza de la inicialización)."""

    def __init__(self, semillas=(2035, 1, 2, 3, 4), **kw):
        self.miembros = [MLP(semilla=s, **kw) for s in semillas]
        self.nombre = "Ensamble ×%d · %s" % (len(semillas), self.miembros[0].nombre)

    def fit(self, X, Y):
        for m in self.miembros:
            m.fit(X, Y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.miembros], axis=0)


def aplica_verde_minimo(Y_pred, gmin=None, verde_util=VERDE_UTIL):
    """Posprocesamiento: fases bajo el mínimo se fijan en gmin y el resto se reparte proporcionalmente."""
    gmin = SUPUESTOS["verde_min"] if gmin is None else gmin
    G = np.asarray(Y_pred, float).copy()
    for i in np.where((G < gmin).any(axis=1))[0]:
        bajo = G[i] < gmin
        resto = verde_util - gmin * bajo.sum()
        G[i, ~bajo] = G[i, ~bajo] / G[i, ~bajo].sum() * resto
        G[i, bajo] = gmin
    return G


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
