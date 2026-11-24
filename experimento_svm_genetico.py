"""
experimento_svm_genetico.py · SVM + ALGORITMO GENÉTICO (experimento, NO lo usa el sistema en vivo)
====================================================================================================
Este código SÍ se corrió de verdad sobre los datos reales del proyecto (no es teórico) para evaluar si
agregar un 4to modelo (SVM) y optimizar los hiperparámetros de Random Forest/SVM con un algoritmo
genético (en vez de dejarlos fijos a mano) mejoraba el sistema. Se decidió NO dejarlo activo porque
rompió la política de métricas mínimas — queda documentado aquí para el informe del curso, con el
resultado real obtenido, no un resultado inventado.

RESULTADO REAL DE LA CORRIDA (2026-11-24, 4424 alumnos, mismo split 80/20 que el sistema en vivo):

    Modelo                            Accuracy  Accuracy 2cl  Recall abandono  Precisión abandono  F1 macro  Cumple política
    Regresión Logística (baseline)     70.3%        83.7%          77.5%             73.3%          0.657         Sí
    Árbol de Decisión                  65.1%        82.3%          66.2%             75.5%          0.615         No
    Random Forest (con genético)       72.4%        83.4%          74.6%             73.9%          0.666         NO (antes sí)
    SVM (con genético)                 72.8%        84.9%          74.3%             77.6%          0.653         No

    Antes de este experimento (Random Forest con hiperparámetros fijos a mano: n_estimators=400,
    max_depth=None, min_samples_leaf=3): accuracy 72.3%, accuracy 2cl 83.4%, recall_abandono 76.8%,
    precisión 72.9%, F1 macro 0.662 — SÍ cumplía la política ("activo": true).

CONCLUSIÓN (la razón real de por qué se revirtió, no un supuesto):
El algoritmo genético se configuró para optimizar F1 macro (el equilibrio general de las 3 clases).
Encontró para Random Forest n_estimators=200, max_depth=14, min_samples_leaf=1 — con eso, el F1 macro
y el accuracy SÍ subieron un poco, pero el recall de Abandono bajó de 76.8% a 74.6%, quedando por
debajo del mínimo exigido por la política (75%). Con ningún modelo cumpliendo la política, el sistema
completo quedó SIN modelo activo ("activo": false) — peor que antes, no mejor, porque la métrica más
importante del negocio (no dejar pasar a un desertor) se rompió a cambio de un promedio general apenas
mejor. SVM, por su lado, mejoró accuracy y precisión pero igual se quedó corto en recall de Abandono
(74.3%), el mismo problema que ya se había visto al probarlo solo, con GridSearchCV, antes de este
experimento con el genético.

La corrección pendiente (no implementada todavía, para una futura iteración si se retoma esto): cambiar
la función que evalúa cada individuo del algoritmo genético para que EXIJA recall_abandono >= 75% como
requisito y, solo entre las combinaciones que lo cumplen, elija la de mejor F1 macro — así no podría
encontrar una combinación que mejore el promedio a costa de romper el mínimo del negocio.
"""
import json
import random

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

import analisis
from analisis import SEMILLA, CATEGORICAS, preprocesador


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# ALGORITMO GENÉTICO (motor genérico, reutilizado para Random Forest y para SVM)
# ══════════════════════════════════════════════════════════════════════════════════════════════════

def algoritmo_genetico(espacio: dict, evaluar, generaciones: int = 6, poblacion_tam: int = 10,
                        prob_mutacion: float = 0.3, avisar=None, etiqueta: str = "",
                        rango_pct: tuple[int, int] = (0, 0)) -> tuple[dict, float]:
    """Algoritmo genético simple (sin librerías externas): busca, dentro de 'espacio' (nombre de
    hiperparámetro → lista de valores posibles), la combinación que mejor puntaje dé según 'evaluar'
    (función que recibe un dict de hiperparámetros y devuelve un número: más alto es mejor).

    1. Población inicial: N combinaciones al azar.
    2. Selección por torneo: se enfrentan 2 al azar, gana la de mejor puntaje.
    3. Cruce uniforme: cada hiperparámetro del hijo se hereda al azar de uno de los 2 padres.
    4. Mutación: con una probabilidad, un hiperparámetro del hijo cambia a otro valor al azar.
    5. Elitismo: el mejor individuo de cada generación pasa intacto a la siguiente."""
    aleatorio = random.Random(SEMILLA)
    nombres = list(espacio.keys())

    def individuo_aleatorio() -> dict:
        return {n: aleatorio.choice(espacio[n]) for n in nombres}

    def cruzar(a: dict, b: dict) -> dict:
        return {n: aleatorio.choice([a[n], b[n]]) for n in nombres}

    def mutar(ind: dict) -> dict:
        ind = dict(ind)
        if aleatorio.random() < prob_mutacion:
            n = aleatorio.choice(nombres)
            ind[n] = aleatorio.choice(espacio[n])
        return ind

    def torneo(con_puntaje: list) -> dict:
        a, b = aleatorio.sample(con_puntaje, 2)
        return a[0] if a[1] >= b[1] else b[0]

    poblacion = [individuo_aleatorio() for _ in range(poblacion_tam)]
    mejor_individuo, mejor_puntaje = None, -1.0

    for generacion in range(generaciones):
        if avisar:
            inicio, fin = rango_pct
            pct = round(inicio + (fin - inicio) * (generacion + 1) / generaciones)
            avisar(f"Algoritmo genético ({etiqueta}): generación {generacion + 1} de {generaciones}…", pct)
        con_puntaje = [(ind, evaluar(ind)) for ind in poblacion]
        con_puntaje.sort(key=lambda par: par[1], reverse=True)
        if con_puntaje[0][1] > mejor_puntaje:
            mejor_individuo, mejor_puntaje = con_puntaje[0]

        siguiente = [con_puntaje[0][0]]
        while len(siguiente) < poblacion_tam:
            siguiente.append(mutar(cruzar(torneo(con_puntaje), torneo(con_puntaje))))
        poblacion = siguiente

    return mejor_individuo, mejor_puntaje


ESPACIO_RANDOM_FOREST = {
    "n_estimators": [100, 150, 200, 300, 400],
    "max_depth": [None, 6, 8, 10, 14],
    "min_samples_leaf": [1, 2, 3, 5, 8],
}

ESPACIO_SVM = {
    "kernel": ["linear", "rbf"],
    "C": [0.1, 0.5, 1, 5, 10, 50],
    "gamma": ["scale", "auto", 0.01, 0.1],
}


def mejor_random_forest(X_ent, y_ent, numericas, avisar=None) -> dict:
    pliegues = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA)

    def evaluar(hiperparametros: dict) -> float:
        modelo = RandomForestClassifier(class_weight="balanced", random_state=SEMILLA, n_jobs=1, **hiperparametros)
        pipeline = Pipeline([("prep", preprocesador(numericas, escalar=False)), ("modelo", modelo)])
        return cross_val_score(pipeline, X_ent, y_ent, cv=pliegues, scoring="f1_macro", n_jobs=-1).mean()

    mejor, _ = algoritmo_genetico(ESPACIO_RANDOM_FOREST, evaluar, generaciones=5, poblacion_tam=8,
                                  avisar=avisar, etiqueta="Random Forest", rango_pct=(26, 33))
    return mejor


def mejor_svm(X_ent, y_ent, numericas, avisar=None) -> dict:
    pliegues = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA)

    def evaluar(hiperparametros: dict) -> float:
        parametros = {k: v for k, v in hiperparametros.items() if not (k == "gamma" and hiperparametros["kernel"] == "linear")}
        modelo = SVC(class_weight="balanced", random_state=SEMILLA, **parametros)
        pipeline = Pipeline([("prep", preprocesador(numericas, escalar=True)), ("modelo", modelo)])
        return cross_val_score(pipeline, X_ent, y_ent, cv=pliegues, scoring="f1_macro", n_jobs=-1).mean()

    mejor, _ = algoritmo_genetico(ESPACIO_SVM, evaluar, avisar=avisar, etiqueta="SVM", rango_pct=(34, 41))
    return mejor


def candidatos_con_svm(hiperparametros_rf: dict | None = None, hiperparametros_svm: dict | None = None) -> dict:
    """Igual que analisis.candidatos(), pero con un 4to modelo (SVM) agregado. No se usa en el sistema
    en vivo — ver la conclusión arriba."""
    base = analisis.candidatos()
    hiperparametros_rf = hiperparametros_rf or {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 3}
    hiperparametros_svm = hiperparametros_svm or {"kernel": "rbf", "C": 1.0, "gamma": "scale"}
    base["Random Forest"] = ("Predictivo", RandomForestClassifier(class_weight="balanced", random_state=SEMILLA,
                                                                  n_jobs=-1, **hiperparametros_rf), False)
    base["SVM"] = ("Predictivo", SVC(probability=True, class_weight="balanced", random_state=SEMILLA,
                                     **hiperparametros_svm), True)
    return base


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# GUARDAR RESULTADOS PARA LA PANTALLA DE COMPARACIÓN (app.py los lee desde ARCHIVO_COMPARACION)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
ALTERNATIVAS = analisis.RAIZ / "modelos" / "alternativas"
ARCHIVO_COMPARACION = analisis.RESULTADOS / "comparacion_alternativas.json"


def ejecutar(progreso=None) -> dict:
    """Entrena Random Forest+genético y SVM+genético sobre EL MISMO split 80/20 que usa el sistema en
    vivo, y guarda sus pipelines + métricas + matriz de confusión para que app.py pueda mostrarlos en
    la pantalla de comparación. No toca modelos/modelo_temprano.joblib (el modelo activo real)."""
    avisar = progreso or (lambda texto, pct: print(f"[{pct}%] {texto}"))
    ALTERNATIVAS.mkdir(parents=True, exist_ok=True)

    avisar("Leyendo datos limpios…", 5)
    hojas = pd.read_excel(analisis.main.ARCHIVO_CLEAN, sheet_name=None)
    datos = hojas["dataset_modelo"]
    X = datos.drop(columns=["id_anonimo", "clase_real"])
    y = datos["clase_real"].map(analisis.CLASES.index).to_numpy()
    numericas = [c for c in X.columns if c not in CATEGORICAS]
    i_ent, i_pru = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=SEMILLA)
    X_ent, X_pru, y_ent, y_pru = X.iloc[i_ent], X.iloc[i_pru], y[i_ent], y[i_pru]

    avisar("Algoritmo genético: optimizando Random Forest…", 15)
    hp_rf = mejor_random_forest(X_ent, y_ent, numericas, avisar)
    avisar("Algoritmo genético: optimizando SVM…", 40)
    hp_svm = mejor_svm(X_ent, y_ent, numericas, avisar)

    modelos_alternativos = {
        "Random Forest + genético": ("Predictivo",
            RandomForestClassifier(class_weight="balanced", random_state=SEMILLA, n_jobs=-1, **hp_rf), False),
        "SVM + genético": ("Predictivo",
            SVC(probability=True, class_weight="balanced", random_state=SEMILLA, **hp_svm), True),
    }

    resultados = {}
    pliegues = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    for n, (nombre, (papel, estimador, escalar)) in enumerate(modelos_alternativos.items()):
        avisar(f"Entrenando {nombre}…", 70 + n * 12)
        pipeline = Pipeline([("prep", preprocesador(numericas, escalar)), ("modelo", estimador)])
        fuera_de_pliegue = cross_val_predict(pipeline, X_ent, y_ent, cv=pliegues, method="predict_proba", n_jobs=1)
        umbral = analisis.elegir_umbral(y_ent, fuera_de_pliegue)
        pipeline.fit(X_ent, y_ent)
        y_pred = analisis.predecir(pipeline.predict_proba(X_pru), umbral)
        resultado = analisis.metricas(y_pru, y_pred)
        resultado["umbral_abandono"] = umbral
        resultado["cumple_politica"] = analisis.cumple_politica(resultado)
        resultado["hiperparametros"] = hp_rf if "Random Forest" in nombre else hp_svm

        # 1. Acierto por clase + matriz de confusión.
        tabla_clase, matriz = analisis.reporte_por_clase(y_pru, y_pred)
        resultado["reporte_por_clase"] = tabla_clase.to_dict(orient="records")
        resultado["matriz_confusion"] = matriz.to_dict(orient="records")

        # 2. Qué variables influyen más (importancia por permutación).
        importancia = analisis.importancia_variables(pipeline, X_pru, y_pru)
        resultado["importancia_variables"] = importancia.head(10).to_dict(orient="records")

        # 3. Fuga temporal (qué pasaría si se usaran notas del 2º semestre) — con un clon sin entrenar
        #    del mismo estimador, para no pisar el pipeline ya entrenado que se va a guardar.
        avisar(f"{nombre}: midiendo fuga temporal…", 70 + n * 12 + 5)
        tabla_fuga = medir_fuga_alternativa(hojas, X, datos, i_ent, i_pru, y_ent, y_pru, numericas,
                                           clone(estimador), escalar, umbral, resultado)
        resultado["fuga_temporal"] = tabla_fuga.to_dict(orient="records")

        resultados[nombre] = resultado
        archivo = ALTERNATIVAS / (nombre.replace(" ", "_").replace("+", "mas") + ".joblib")
        joblib.dump({"pipeline": pipeline, "umbral_abandono": umbral, "algoritmo": nombre,
                    "variables": list(X.columns), "clases": analisis.CLASES}, archivo)
        resultados[nombre]["archivo"] = str(archivo)

    ARCHIVO_COMPARACION.write_text(json.dumps(resultados, ensure_ascii=False, indent=2, default=str))
    avisar("¡Comparación de alternativas completada!", 100)
    return resultados


def medir_fuga_alternativa(hojas, X, datos, i_ent, i_pru, y_ent, y_pru, numericas, estimador_sin_entrenar,
                           escalar, umbral, resultado) -> pd.DataFrame:
    """Igual que analisis.medir_fuga_temporal(), pero recibe el estimador directo (los modelos de este
    experimento no viven en analisis.candidatos(), así que no se pueden buscar por nombre ahí)."""
    rendimiento = hojas["rendimiento_semestral"]
    segundo = rendimiento[rendimiento["semestre"] == 2].drop(columns="semestre").set_index("id_anonimo").add_suffix("_2s")
    X_fuga = X.join(segundo.reindex(datos["id_anonimo"]).reset_index(drop=True))
    # Alumnos sin 2º semestre quedan con esas columnas vacías (NaN). Random Forest las tolera, pero SVM
    # no acepta NaN — se rellenan con 0 (sin 2º semestre = 0 cursos/evaluaciones, tiene sentido real).
    X_fuga[list(segundo.columns)] = X_fuga[list(segundo.columns)].fillna(0)
    fuga = Pipeline([("prep", preprocesador(numericas + list(segundo.columns), escalar)), ("modelo", estimador_sin_entrenar)])
    fuga.fit(X_fuga.iloc[i_ent], y_ent)
    con_fuga = analisis.metricas(y_pru, analisis.predecir(fuga.predict_proba(X_fuga.iloc[i_pru]), umbral))
    return pd.DataFrame([
        {"modelo": "Temprano (matrícula + 1er semestre) — el que se usa",
         **{k: resultado[k] for k in analisis.POLITICA}, "accuracy": resultado["accuracy"]},
        {"modelo": "Con 2º semestre (fuga temporal) — solo comparación", **con_fuga},
    ])


if __name__ == "__main__":
    ejecutar()
