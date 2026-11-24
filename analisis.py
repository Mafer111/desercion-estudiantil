"""
analisis.py · ANÁLISIS Y MACHINE LEARNING
=========================================
Toma los datos limpios de main.py, entrena los modelos, mide qué tan bien predicen y calcula el riesgo de
cada alumno. Es el equivalente al analisis.py del video.

    data/clean/estudiantes_limpios.xlsx  ──►  analisis.py  ──►  data/resultados/ + modelos/

Pasos (función ejecutar, al final del archivo):
    PASO 1. Leer los datos limpios
    PASO 2. Separar 80 % para entrenar y 20 % para probar
    PASO 3. Entrenar los 3 modelos con validación cruzada y elegir el umbral de cada uno
    PASO 4. Elegir el modelo del sistema según la política de rendimiento
    PASO 5. Medir la fuga temporal (qué pasaría si se usaran notas del 2º semestre)
    PASO 6. Evaluar el modelo elegido: matriz de confusión, reporte por clase, variables importantes y ética
    PASO 7. Predecir el riesgo de todos los alumnos y aplicar las reglas de negocio
    PASO 8. Guardar resultados (Excel, gráficos y el modelo entrenado)

Uso:  python analisis.py   (también lo ejecuta app.py con el botón "Procesar archivos")
"""
import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")                     # gráficos sin pantalla (el servidor no tiene ventana)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

import main
from main import (ABANDONO, CLASES, REGULAR, REZAGO, SIN_APROBAR, SIN_CARGA, SIN_RENDIR,
                  estado_semestre)

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 1 · CONFIGURACIÓN
# ══════════════════════════════════════════════════════════════════════════════════════════════════
RAIZ = Path(__file__).parent
RESULTADOS = RAIZ / "data" / "resultados"
GRAFICOS = RESULTADOS / "graficos"
MODELOS = RAIZ / "modelos"
ARCHIVO_MODELO = MODELOS / "modelo_temprano.joblib"
ARCHIVO_RESUMEN = RESULTADOS / "resumen.json"
SEMILLA = 42                              # fija el azar: cada ejecución da los mismos resultados

# Variables con códigos (carrera, ocupación…): el modelo las convierte en columnas 0/1 (one-hot).
CATEGORICAS = ["estado_civil", "modalidad_ingreso", "carrera", "formacion_previa", "nivel_educativo_madre",
               "nivel_educativo_padre", "ocupacion_madre", "ocupacion_padre"]

# Datos sensibles: NO entran al modelo; solo se usan para revisar que trate igual a todos (auditoría ética).
GRUPOS_ETICOS = {"genero": "Género", "nacionalidad": "Nacionalidad", "internacional": "Internacional",
                 "necesidades_especiales": "Necesidades especiales"}


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 2 · POLÍTICA DE RENDIMIENTO: un modelo solo se activa si alcanza TODOS los mínimos
# - El recall de abandono es el indicador principal: lo grave es no detectar a un alumno que se va.
# - La accuracy se mide en 2 clases (¿abandona sí/no?), como los estudios del 75–95 % que cita el PDF.
# - El F1 macro (promedio de las 3 clases) obliga a distinguir Matrícula continua de Graduación.
# - La accuracy en 3 clases se calcula y se muestra, pero no bloquea.
# ══════════════════════════════════════════════════════════════════════════════════════════════════
POLITICA = {
    "recall_abandono": {"nombre": "Recall de Abandono", "minimo": 0.75, "meta": 0.80},
    "accuracy_2_clases": {"nombre": "Accuracy en 2 clases", "minimo": 0.75, "meta": 0.85},
    "f1_macro": {"nombre": "F1 macro (3 clases)", "minimo": 0.65, "meta": 0.70},
    "precision_abandono": {"nombre": "Precisión de Abandono", "minimo": 0.65, "meta": 0.75},
}


def cumple_politica(metricas: dict) -> bool:
    return all(metricas[k] >= v["minimo"] for k, v in POLITICA.items())


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 3 · REGLAS DE NEGOCIO: se aplican DESPUÉS del modelo
# El modelo da probabilidades; las reglas corrigen los casos en que el dataset llevaría a marcar como
# desertor a alguien que no lo es, y explican cada decisión en lenguaje simple. Solo usan el 1er semestre.
# ══════════════════════════════════════════════════════════════════════════════════════════════════
REVISAR = "Revisar: datos incompletos"    # clase extra: el alumno pasa a un tutor en vez de etiquetarse
UMBRAL_ALTO = 0.60                        # probabilidad de abandono desde la que el riesgo es "Alto"
UMBRAL_MEDIO = 0.30                       # … y desde la que es "Medio"
EDAD_REZAGO = 23                          # dentro del rezago+al día, el abandono real cambia mucho antes/después

REGLAS = {
    "R01": "Sin cursos registrados en el 1er semestre: dato faltante, no se declara abandono por notas.",
    "R02": "Inscrito pero no rindió ninguna evaluación: abandono silencioso.",
    "R03": "Rezago con pagos al día y 23 años o menos: resultado incierto en los datos (47 % abandona, 47 % sigue "
           "matriculado); requiere seguimiento cercano, no se fuerza una clase.",
    "R04": "Rezago o sin aprobar y con pagos atrasados: riesgo alto.",
    "R05": "Buen rendimiento pero pagos atrasados o deuda: riesgo económico.",
    "R06": "Becado, al día y con rendimiento regular: factor protector.",
    "R07": "Rezago con pagos al día pero mayor de 23 años: en los datos, el 82 % de estos alumnos sí abandonó "
           "(la edad rompe el empate que deja R03).",
}


def nivel_riesgo(prob_abandono: float) -> str:
    if prob_abandono >= UMBRAL_ALTO:
        return "Alto"
    if prob_abandono >= UMBRAL_MEDIO:
        return "Medio"
    return "Bajo"


def aplicar_reglas(prob_abandono: float, clase_modelo: str, alumno: dict) -> dict:
    """Revisa la predicción del modelo con las reglas R01–R06 y devuelve la clasificación final, el nivel de
    riesgo, la explicación y la recomendación.
    alumno necesita: inscritas_1s, evaluaciones_1s, aprobadas_1s, pagos_al_dia, deudor, becado."""
    estado = estado_semestre(alumno["inscritas_1s"], alumno["evaluaciones_1s"], alumno["aprobadas_1s"])
    al_dia = alumno["pagos_al_dia"] == 1 and alumno["deudor"] == 0
    clase, nivel = clase_modelo, nivel_riesgo(prob_abandono)
    aplicadas = []

    if estado == SIN_CARGA:                                   # R01: sin datos → lo revisa un tutor
        if clase == ABANDONO:
            clase = REVISAR
        aplicadas.append(("R01", "No hay cursos registrados en el 1er semestre. Puede ser un dato faltante de su "
                                 "carrera; un tutor debe confirmar su situación antes de tratarlo como abandono."))
    elif estado == SIN_RENDIR:                                # R02: abandono silencioso
        clase, nivel = ABANDONO, "Alto"
        aplicadas.append(("R02", f"Se inscribió en {alumno['inscritas_1s']:.0f} cursos pero no rindió ninguna evaluación."))
    elif estado in (REZAGO, SIN_APROBAR) and not al_dia:      # R04: académico + económico
        clase, nivel = ABANDONO, "Alto"
        aplicadas.append(("R04", f"Aprobó {alumno['aprobadas_1s']:.0f} de {alumno['inscritas_1s']:.0f} cursos y tiene "
                                 "pagos atrasados o deuda."))
    elif estado == REZAGO and al_dia and alumno["edad_ingreso"] > EDAD_REZAGO:  # R07: rezago + al día + mayor
        clase, nivel = ABANDONO, "Alto"
        aplicadas.append(("R07", f"Aprobó {alumno['aprobadas_1s']:.0f} de {alumno['inscritas_1s']:.0f} cursos, paga "
                                 f"al día, pero tiene {alumno['edad_ingreso']:.0f} años: en alumnos así, la mayoría "
                                 "sí abandona."))
    elif estado == REZAGO and al_dia:                         # R03: rezago + al día + joven → empate real
        nivel = "Medio" if nivel == "Bajo" else nivel
        aplicadas.append(("R03", f"Aprobó {alumno['aprobadas_1s']:.0f} de {alumno['inscritas_1s']:.0f} cursos y paga "
                                 "al día: en alumnos jóvenes como él, el resultado está empatado en los datos. "
                                 "Necesita seguimiento cercano."))
    elif estado == REGULAR and not al_dia:                    # R05: riesgo económico
        nivel = "Medio" if nivel == "Bajo" else nivel
        aplicadas.append(("R05", "Va bien en sus cursos, pero tiene pagos atrasados o deuda."))

    if estado == REGULAR and al_dia and alumno.get("becado") == 1:   # R06: factor protector
        aplicadas.append(("R06", "Es becado, paga al día y aprueba la mayoría de sus cursos."))

    return {
        "estado_1s": estado,
        "clase_final": clase,
        "nivel_riesgo": nivel,
        "reglas": ", ".join(codigo for codigo, _ in aplicadas) or "—",
        "explicacion": " ".join(texto for _, texto in aplicadas) or "Sin reglas especiales: se mantiene la predicción del modelo.",
        "recomendacion": recomendacion(clase, nivel, aplicadas),
    }


def recomendacion(clase: str, nivel: str, aplicadas: list) -> str:
    """Qué debe hacer la institución con el alumno."""
    codigos = {codigo for codigo, _ in aplicadas}
    if clase == REVISAR:
        return "Verificar con la oficina académica si el alumno sigue matriculado."
    if "R04" in codigos or "R05" in codigos:
        return "Derivar a bienestar estudiantil (becas, fraccionamiento de pagos) y a tutoría."
    if "R02" in codigos:
        return "Contactar al alumno de inmediato: dejó de asistir a evaluaciones."
    if nivel == "Alto":
        return "Tutoría académica prioritaria y seguimiento quincenal."
    if nivel == "Medio":
        return "Tutoría académica y seguimiento mensual."
    return "Seguimiento regular."


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 4 · LOS 3 MODELOS DE MACHINE LEARNING
# Elegidos entre los 5 que recomienda el PDF ("Principales Modelos y Algoritmos Utilizados").
# KNN, SVM y Red Neuronal se probaron y se descartaron: KNN mide distancias entre códigos (carrera 9500,
# ocupación 171) que no significan nada; SVM dejaba escapar desertores y no se puede explicar; la Red
# Neuronal confundía Matrícula continua con Graduación y necesita muchos más datos.
# Papel de cada uno:
#   Baseline     → punto de comparación obligatorio: el modelo del sistema solo vale si lo iguala o supera.
#   Explicativo  → sus reglas se pueden leer y contrastar con las reglas de negocio.
#   Predictivo   → el modelo que el sistema usa para calcular el riesgo de cada alumno.
# ══════════════════════════════════════════════════════════════════════════════════════════════════
PAPELES_ELEGIBLES = ("Explicativo", "Predictivo")


def candidatos() -> dict:
    """nombre → (papel, modelo, ¿escalar numéricas?). Todos equilibran las 3 clases (class_weight="balanced")
    porque Matrícula continua (794 alumnos) es mucho más pequeña que Graduación (2 209): sin equilibrio el
    modelo la ignoraría (técnica de balanceo de clases)."""
    return {
        # PDF punto 1 · Regresión Logística: suma ponderada de las variables → probabilidad. Cada variable tiene un
        # peso con signo (sube o baja el riesgo), por eso es la más fácil de interpretar. Es la línea base.
        "Regresión Logística (baseline)": ("Baseline", LogisticRegression(max_iter=3000, class_weight="balanced"), True),

        # PDF punto 3 · Árbol de Decisión: preguntas sí/no encadenadas ("¿aprobó menos del 50 %?" → "¿paga al día?"
        # → …). Profundidad máxima 5 para que siga siendo legible; hojas de al menos 20 alumnos para no memorizar.
        "Árbol de Decisión": ("Explicativo", DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight="balanced",
                                                                    random_state=SEMILLA), False),

        # PDF punto 3 · Random Forest: 400 árboles, cada uno entrenado con una muestra distinta de alumnos y
        # variables; vota la mayoría. Más estable que un solo árbol y resistente a datos ruidosos.
        "Random Forest": ("Predictivo", RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced",
                                                                random_state=SEMILLA, n_jobs=-1), False),
    }


def preprocesador(numericas: list, escalar: bool = True) -> ColumnTransformer:
    """Convierte los datos al formato que necesitan los modelos.
    - Categóricas (carrera, ocupación…): one-hot, una columna 0/1 por código. Los códigos con menos de 20
      alumnos se agrupan en "otros" para no crear columnas casi vacías.
    - Numéricas: se estandarizan (media 0, desviación 1) para la Regresión Logística, que compara los pesos de
      variables con escalas distintas (edad, notas, PIB). Los árboles no lo necesitan, y sin escalar sus reglas
      se leen en unidades reales ("nota_admision <= 125" en vez de "<= -0,3")."""
    return ColumnTransformer([
        ("categoricas", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CATEGORICAS),
        ("numericas", StandardScaler() if escalar else "passthrough", numericas),
    ])


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 5 · MÉTRICAS Y UMBRAL DE DECISIÓN
# ══════════════════════════════════════════════════════════════════════════════════════════════════
def metricas(y_real, y_pred) -> dict:
    """accuracy: % de alumnos en su clase correcta (3 clases).
    accuracy_2_clases: % de aciertos en "¿abandona o no?" (sin distinguir Matrícula continua de Graduación).
    recall_abandono: de los que SÍ abandonaron, % detectado (lo más importante: no dejar a nadie sin ayuda).
    precision_abandono: de los marcados como Abandono, % que abandonó de verdad (pocas falsas alarmas).
    f1_macro: equilibrio entre recall y precisión, promediado en las 3 clases."""
    abandono = CLASES.index(ABANDONO)
    return {
        "accuracy": accuracy_score(y_real, y_pred),
        "accuracy_2_clases": accuracy_score(np.asarray(y_real) == abandono, np.asarray(y_pred) == abandono),
        "recall_abandono": recall_score(y_real, y_pred, labels=[abandono], average="macro", zero_division=0),
        "precision_abandono": precision_score(y_real, y_pred, labels=[abandono], average="macro", zero_division=0),
        "f1_macro": f1_score(y_real, y_pred, labels=[0, 1, 2], average="macro", zero_division=0),
    }


def predecir(probabilidades: np.ndarray, umbral: float) -> np.ndarray:
    """Abandono si su probabilidad alcanza el umbral; si no, la más probable entre las otras dos clases.
    (0 = Abandono, 1 = Matrícula continua, 2 = Graduación)"""
    otras = probabilidades[:, 1:].argmax(axis=1) + 1
    return np.where(probabilidades[:, 0] >= umbral, 0, otras)


def elegir_umbral(y_real, probabilidades) -> float:
    """Elige desde qué probabilidad se marca Abandono, usando solo predicciones de la validación cruzada
    (datos de entrenamiento; el 20 % de prueba nunca se toca).
    1º Entre los umbrales que cumplen TODOS los mínimos con un margen de 0,02, el de mejor F1 macro: una vez
       asegurado el recall, conviene el que mejor equilibra las 3 clases (bajarlo más solo suma falsas alarmas).
    2º Si ninguno cumple todo, el de más recall que cumpla las demás métricas.
    3º Si tampoco, el de mejor F1 macro."""
    umbrales = [round(float(u), 2) for u in np.arange(0.20, 0.61, 0.01)]
    medidas = {u: metricas(y_real, predecir(probabilidades, u)) for u in umbrales}
    cumplen_todo = [u for u in umbrales if all(medidas[u][k] >= v["minimo"] + 0.02 for k, v in POLITICA.items())]
    if cumplen_todo:
        return max(cumplen_todo, key=lambda u: (medidas[u]["f1_macro"], medidas[u]["recall_abandono"]))
    cumplen_resto = [u for u in umbrales if all(medidas[u][k] >= v["minimo"] + 0.02
                                                 for k, v in POLITICA.items() if k != "recall_abandono")]
    if cumplen_resto:
        return max(cumplen_resto, key=lambda u: (medidas[u]["recall_abandono"], medidas[u]["f1_macro"]))
    return max(umbrales, key=lambda u: medidas[u]["f1_macro"])


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 6 · FUNCIONES DE CADA PASO
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# ── PASO 3 · Entrenar y comparar ──────────────────────────────────────────────────────────────────
def entrenar_modelos(X_ent, y_ent, X_pru, y_pru, numericas, avisar) -> tuple[pd.DataFrame, dict]:
    """Para cada modelo: validación cruzada de 5 partes (solo con el 80 % de entrenamiento) para elegir su
    umbral, entrenamiento final con todo el 80 % y evaluación con el 20 % de prueba."""
    comparacion, entrenados = [], {}
    pliegues = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    for n, (nombre, (papel, estimador, escalar)) in enumerate(candidatos().items()):
        avisar(f"Entrenando {nombre}…", 30 + n * 14)
        pipeline = Pipeline([("prep", preprocesador(numericas, escalar)), ("modelo", estimador)])
        # Cada alumno de entrenamiento se predice con un modelo que no lo vio → con eso se elige el umbral.
        fuera_de_pliegue = cross_val_predict(pipeline, X_ent, y_ent, cv=pliegues, method="predict_proba", n_jobs=1)
        umbral = elegir_umbral(y_ent, fuera_de_pliegue)
        cv = metricas(y_ent, predecir(fuera_de_pliegue, umbral))
        # Entrenamiento final y evaluación con alumnos que el modelo nunca vio.
        pipeline.fit(X_ent, y_ent)
        resultado = metricas(y_pru, predecir(pipeline.predict_proba(X_pru), umbral))
        entrenados[nombre] = (pipeline, umbral)
        comparacion.append({"modelo": nombre, "papel": papel, **resultado, "umbral_abandono": umbral,
                            "recall_abandono_cv": cv["recall_abandono"], "f1_macro_cv": cv["f1_macro"],
                            "cumple_politica": cumple_politica(resultado)})
    return pd.DataFrame(comparacion), entrenados


# ── PASO 4 · Elegir ───────────────────────────────────────────────────────────────────────────────
def elegir_modelo(comparacion: pd.DataFrame) -> pd.Series:
    """Solo pueden ser el modelo del sistema los de papel Explicativo o Predictivo que cumplan la política y
    superen al baseline. Si ninguno lo logra, se toma el mejor elegible aunque cumpla la política
    (y si tampoco la cumple, se guarda pero queda inactivo). Desempate: más recall, luego más F1."""
    baseline = comparacion.iloc[0]
    comparacion["mejora_recall_vs_baseline"] = comparacion["recall_abandono"] - baseline["recall_abandono"]
    elegibles = comparacion[comparacion["papel"].isin(PAPELES_ELEGIBLES)]
    aptos = elegibles[elegibles["cumple_politica"] & (elegibles["mejora_recall_vs_baseline"] > 0)]
    elegido = (aptos if not aptos.empty else elegibles).sort_values(["recall_abandono", "f1_macro"], ascending=False).iloc[0]
    comparacion["elegido"] = comparacion["modelo"] == elegido["modelo"]
    return elegido


# ── PASO 5 · Fuga temporal ────────────────────────────────────────────────────────────────────────
def medir_fuga_temporal(hojas, X, datos, i_ent, i_pru, y_ent, y_pru, numericas, elegido, umbral) -> pd.DataFrame:
    """Entrena el mismo modelo agregando las notas del 2º semestre (información que todavía no existe cuando
    hay que avisar) solo para mostrar cuánto "infla" las métricas. Nunca se usa para predecir."""
    rendimiento = hojas["rendimiento_semestral"]
    segundo = rendimiento[rendimiento["semestre"] == 2].drop(columns="semestre").set_index("id_anonimo").add_suffix("_2s")
    X_fuga = X.join(segundo.reindex(datos["id_anonimo"]).reset_index(drop=True))
    _, estimador, escalar = candidatos()[elegido["modelo"]]
    fuga = Pipeline([("prep", preprocesador(numericas + list(segundo.columns), escalar)), ("modelo", estimador)])
    fuga.fit(X_fuga.iloc[i_ent], y_ent)
    con_fuga = metricas(y_pru, predecir(fuga.predict_proba(X_fuga.iloc[i_pru]), umbral))
    return pd.DataFrame([
        {"modelo": "Temprano (matrícula + 1er semestre) — el que se usa", **elegido[list(POLITICA) + ["accuracy"]].to_dict()},
        {"modelo": "Con 2º semestre (fuga temporal) — solo comparación", **con_fuga},
    ])


# ── PASO 6 · Evaluar el modelo elegido ────────────────────────────────────────────────────────────
def grafico_confusion(y_real, y_pred, titulo: str) -> None:
    """Matriz de confusión: filas = lo que realmente pasó, columnas = lo que predijo el modelo."""
    fig, eje = plt.subplots(figsize=(6.4, 5.2))
    ConfusionMatrixDisplay.from_predictions(y_real, y_pred, labels=[0, 1, 2], display_labels=CLASES,
                                            cmap="Blues", ax=eje, colorbar=False)
    reales = np.bincount(y_real, minlength=3)
    eje.set_yticks(range(3), [f"{c}\n({n} alumnos)" for c, n in zip(CLASES, reales)])
    eje.set_title(titulo, fontsize=10)
    eje.set_xlabel("Predicción del modelo")
    eje.set_ylabel("Clase real")
    fig.tight_layout()
    fig.savefig(GRAFICOS / "matriz_confusion.png", dpi=130)
    plt.close(fig)


def reporte_por_clase(y_real, y_pred) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Precisión, recall y F1 de cada clase (como classification_report) + la matriz de confusión en números."""
    precision, recall, f1, alumnos = precision_recall_fscore_support(y_real, y_pred, labels=[0, 1, 2], zero_division=0)
    tabla = pd.DataFrame({"clase": CLASES, "alumnos_reales": alumnos, "recall": recall,
                          "precision": precision, "f1": f1})
    matriz = pd.DataFrame(confusion_matrix(y_real, y_pred, labels=[0, 1, 2]), index=CLASES, columns=CLASES)
    return tabla, matriz.rename_axis("real").reset_index()


def importancia_variables(pipeline, X_prueba, y_prueba) -> pd.DataFrame:
    """Importancia por permutación: se desordena cada variable y se mide cuánto empeora el F1 del modelo."""
    resultado = permutation_importance(pipeline, X_prueba, y_prueba, n_repeats=5, random_state=SEMILLA,
                                       scoring="f1_macro", n_jobs=-1)
    return pd.DataFrame({"variable": X_prueba.columns, "importancia": resultado.importances_mean}) \
        .sort_values("importancia", ascending=False).reset_index(drop=True)


def reglas_del_arbol(pipeline: Pipeline) -> pd.DataFrame:
    """Las reglas que aprendió el Árbol de Decisión (4 niveles), en texto, para compararlas con R01–R06."""
    def legible(columna: str) -> str:        # 'categoricas__carrera_9500' → 'carrera=9500'
        columna = columna.split("__", 1)[-1]
        for categorica in CATEGORICAS:
            if columna.startswith(categorica + "_"):
                return f"{categorica}={columna[len(categorica) + 1:]}"
        return columna

    nombres = [legible(c) for c in pipeline.named_steps["prep"].get_feature_names_out()]
    texto = export_text(pipeline.named_steps["modelo"], feature_names=nombres, class_names=CLASES, max_depth=4, decimals=2)
    return pd.DataFrame({"regla": texto.splitlines()})


def auditoria_etica(y_real, y_pred, grupos: pd.DataFrame) -> pd.DataFrame:
    """Para cada grupo (género, nacionalidad…): accuracy, recall de abandono y % de falsas alarmas.
    Si el modelo se equivoca mucho más con un grupo que con otro, hay sesgo."""
    abandono = CLASES.index(ABANDONO)
    filas = []
    for col, nombre in GRUPOS_ETICOS.items():
        for valor in grupos[col].unique():
            m = (grupos[col] == valor).to_numpy()
            reales, predichos = y_real[m], y_pred[m]
            no_abandono = reales != abandono
            filas.append({
                "atributo": nombre, "grupo": valor, "alumnos": int(m.sum()),
                "accuracy": accuracy_score(reales, predichos),
                "recall_abandono": recall_score(reales, predichos, labels=[abandono], average="macro", zero_division=0)
                if (reales == abandono).any() else np.nan,
                "falsas_alarmas": float((predichos[no_abandono] == abandono).mean()) if no_abandono.any() else np.nan,
            })
    tabla = pd.DataFrame(filas)
    tabla["muestra_suficiente"] = np.where(tabla["alumnos"] >= 30, "Sí", "No (no concluyente)")
    return tabla


# ── PASO 7 · Predecir y aplicar reglas ────────────────────────────────────────────────────────────
def predecir_todos(modelo, umbral, X, datos, estudiantes, i_pru) -> pd.DataFrame:
    """Riesgo de los 4 424 alumnos: probabilidad del modelo + clasificación final con las reglas de negocio."""
    probabilidades = modelo.predict_proba(X)
    clases_modelo = predecir(probabilidades, umbral)
    de_prueba = set(i_pru)
    filas = []
    for i, fila in datos.iterrows():
        prob = probabilidades[i]
        clase_modelo = CLASES[clases_modelo[i]]
        filas.append({
            "id_anonimo": fila["id_anonimo"], "carrera": estudiantes.at[i, "carrera"],
            "uso_en_modelo": "Prueba" if i in de_prueba else "Entrenamiento",
            "prob_abandono": prob[0], "prob_matricula_continua": prob[1], "prob_graduacion": prob[2],
            "clase_modelo": clase_modelo,
            **aplicar_reglas(prob[0], clase_modelo, fila.to_dict()),
            "clase_real": fila["clase_real"],
        })
    return pd.DataFrame(filas)


def efecto_reglas(predicciones, i_pru, y_pru, y_pred) -> pd.DataFrame:
    """Compara las métricas del modelo solo y del modelo + reglas, en los alumnos de prueba.
    "Revisar" cuenta como "no es abandono", salvo en la última columna (llega a un tutor = sí se detecta)."""
    final = predicciones.iloc[i_pru]["clase_final"].map(lambda c: CLASES.index(c) if c in CLASES else -1).to_numpy()
    efecto = pd.DataFrame([
        {"etapa": "Modelo de Machine Learning", **metricas(y_pru, y_pred)},
        {"etapa": "Machine Learning + reglas de negocio", **metricas(y_pru, final)},
    ])
    efecto["casos_a_revisar"] = [0, int((final == -1).sum())]
    alertas = np.isin(final, [0, -1])
    efecto["recall_abandono_con_revision"] = [efecto.at[0, "recall_abandono"], float(alertas[y_pru == 0].mean())]
    return efecto


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 7 · PROCESO COMPLETO (lo que se ejecuta al pulsar "Procesar archivos", después de main.py)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
def ejecutar(progreso=None) -> dict:
    """Corre los 8 pasos en orden. progreso(texto, porcentaje) es opcional: la app lo usa para su barra."""
    avisar = progreso or (lambda texto, pct: print(f"[{pct:3d}%] {texto}"))
    for carpeta in (RESULTADOS, GRAFICOS, MODELOS):
        carpeta.mkdir(parents=True, exist_ok=True)

    # PASO 1 · Leer los datos limpios.
    avisar("Leyendo datos limpios…", 5)
    hojas = pd.read_excel(main.ARCHIVO_CLEAN, sheet_name=None)
    datos = hojas["dataset_modelo"]
    estudiantes = hojas["estudiantes"]

    # PASO 2 · Separar 80 % entrenamiento / 20 % prueba, manteniendo la proporción de las 3 clases.
    avisar("Dividiendo entrenamiento (80 %) y prueba (20 %)…", 25)
    X = datos.drop(columns=["id_anonimo", "clase_real"])
    y = datos["clase_real"].map(CLASES.index).to_numpy()
    numericas = [c for c in X.columns if c not in CATEGORICAS]
    i_ent, i_pru = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=SEMILLA)
    X_ent, X_pru, y_ent, y_pru = X.iloc[i_ent], X.iloc[i_pru], y[i_ent], y[i_pru]

    # PASO 3 · Entrenar los 3 modelos y PASO 4 · Elegir el del sistema.
    comparacion, entrenados = entrenar_modelos(X_ent, y_ent, X_pru, y_pru, numericas, avisar)
    elegido = elegir_modelo(comparacion)
    modelo, umbral = entrenados[elegido["modelo"]]

    # PASO 5 · Fuga temporal.
    avisar("Midiendo el efecto de la fuga temporal…", 76)
    tabla_fuga = medir_fuga_temporal(hojas, X, datos, i_ent, i_pru, y_ent, y_pru, numericas, elegido, umbral)

    # PASO 6 · Evaluar el modelo elegido con los alumnos de prueba.
    avisar("Generando gráficos y auditoría ética…", 82)
    y_pred = predecir(modelo.predict_proba(X_pru), umbral)
    grafico_confusion(y_pru, y_pred, f"{elegido['modelo']} · {len(y_pru)} alumnos de prueba\n"
                                     f"(20 % de {len(y)}; los otros {len(y_ent)} se usaron para entrenar)")
    por_clase, matriz = reporte_por_clase(y_pru, y_pred)
    importancia = importancia_variables(modelo, X_pru, y_pru)
    reglas_arbol = reglas_del_arbol(entrenados["Árbol de Decisión"][0])
    auditoria = auditoria_etica(y_pru, y_pred, estudiantes.iloc[i_pru][list(GRUPOS_ETICOS)].reset_index(drop=True))

    # PASO 7 · Predecir el riesgo de todos los alumnos y aplicar las reglas de negocio.
    avisar("Prediciendo el riesgo y aplicando reglas de negocio…", 90)
    predicciones = predecir_todos(modelo, umbral, X, datos, estudiantes, i_pru)
    efecto = efecto_reglas(predicciones, i_pru, y_pru, y_pred)

    # PASO 8 · Guardar resultados.
    avisar("Guardando resultados…", 96)
    politica = pd.DataFrame([{"indicador": v["nombre"], "clave": k, "minimo": v["minimo"], "meta": v["meta"],
                              "valor_modelo_elegido": elegido[k]} for k, v in POLITICA.items()])
    with pd.ExcelWriter(RESULTADOS / "metricas_modelos.xlsx") as excel:
        comparacion.to_excel(excel, sheet_name="comparacion", index=False)
        politica.to_excel(excel, sheet_name="politica", index=False)
        tabla_fuga.to_excel(excel, sheet_name="fuga_temporal", index=False)
        efecto.to_excel(excel, sheet_name="efecto_reglas", index=False)
        importancia.to_excel(excel, sheet_name="importancia_variables", index=False)
        reglas_arbol.to_excel(excel, sheet_name="reglas_arbol", index=False)
        por_clase.to_excel(excel, sheet_name="por_clase", index=False)
        matriz.to_excel(excel, sheet_name="confusion", index=False)
    auditoria.to_excel(RESULTADOS / "auditoria_etica.xlsx", index=False)
    predicciones.to_excel(RESULTADOS / "predicciones.xlsx", index=False)

    # El modelo entrenado se guarda para que la app lo use en "Evaluar alumno".
    activo = bool(elegido["cumple_politica"])
    joblib.dump({"pipeline": modelo, "umbral_abandono": umbral, "algoritmo": elegido["modelo"], "variables": list(X.columns),
                 "clases": CLASES, "metricas": elegido[list(POLITICA)].to_dict(), "activo": activo,
                 "fecha": datetime.now().isoformat(timespec="seconds")}, ARCHIVO_MODELO)

    # Resumen que muestra la app ("¡Proceso completado!").
    resumen = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "modelo": elegido["modelo"], "activo": activo,
               "umbral_abandono": umbral,
               "metricas": {k: round(float(elegido[k]), 4) for k in list(POLITICA) + ["accuracy"]},
               "alumnos_total": int(len(y)), "alumnos_entrenamiento": int(len(i_ent)), "alumnos_prueba": int(len(i_pru))}
    ARCHIVO_RESUMEN.write_text(json.dumps(resumen, ensure_ascii=False, indent=2))
    avisar("¡Análisis completado!", 100)
    return resumen


if __name__ == "__main__":
    print(ejecutar())
