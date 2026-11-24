"""
main.py · LIMPIEZA DE DATOS (ETL)
=================================
Toma el CSV que subió el usuario (data/raw/), lo limpia y lo deja listo para el análisis
(data/clean/estudiantes_limpios.xlsx). Es el equivalente al main.py del video.

    data/raw/data.csv  ──►  main.py  ──►  data/clean/estudiantes_limpios.xlsx (8 hojas)

Pasos (función ejecutar, al final del archivo):
    PASO 1. Leer el CSV y los catálogos
    PASO 2. Anonimizar: borrar datos personales y traducir los nombres de columnas
    PASO 3. Validar: rechazar filas con valores imposibles
    PASO 4. Imputar: completar datos vacíos
    PASO 5. Detectar valores atípicos (método IQR)
    PASO 6. Separar en tablas: estudiantes, rendimiento por semestre, contexto económico
    PASO 7. Calcular el estado académico de cada semestre
    PASO 8. Preparar la tabla que usará el modelo (sin fuga temporal ni datos sensibles)
    PASO 9. Guardar el Excel con las 8 hojas

Uso:  python main.py      (también lo ejecuta app.py con el botón "Procesar archivos")
"""
from pathlib import Path

import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 1 · CONFIGURACIÓN
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# Carpetas del proyecto (como en el video: raw = lo que llega, clean = lo limpio).
RAIZ = Path(__file__).parent
RAW = RAIZ / "data" / "raw"
CLEAN = RAIZ / "data" / "clean"
ARCHIVO_CLEAN = CLEAN / "estudiantes_limpios.xlsx"

# Las 3 clases de la columna Objetivo. Se mantienen separadas, como pide el PDF del proyecto.
ABANDONO = "Abandono"
CONTINUA = "Matrícula continua"
GRADUACION = "Graduación"
CLASES = [ABANDONO, CONTINUA, GRADUACION]
TRADUCCION_OBJETIVO = {"Dropout": ABANDONO, "Enrolled": CONTINUA, "Graduate": GRADUACION}

# Estados posibles de un semestre (se calculan en el PASO 7 con cursos inscritos, evaluados y aprobados).
SIN_CARGA = "Sin carga registrada"     # 0 cursos inscritos (dato faltante, no necesariamente abandono)
SIN_RENDIR = "Inscrito sin rendir"     # se inscribió pero no dio ninguna evaluación
SIN_APROBAR = "Rindió sin aprobar"     # dio evaluaciones pero no aprobó ningún curso
REZAGO = "Rezago"                      # aprobó menos de la mitad
REGULAR = "Regular"                    # aprobó la mitad o más


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 2 · DICCIONARIO DE DATOS: las 37 columnas del dataset y cómo se tratan
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# Nombre original (inglés) → nombre en español. El orden es el del dataset UCI 697.
COLUMNAS = {
    "Marital Status": "estado_civil",
    "Application mode": "modalidad_ingreso",
    "Application order": "orden_preferencia",
    "Course": "carrera",
    "Daytime/evening attendance": "turno",
    "Previous qualification": "formacion_previa",
    "Previous qualification (grade)": "nota_formacion_previa",
    "Nacionality": "nacionalidad",
    "Mother's qualification": "nivel_educativo_madre",
    "Father's qualification": "nivel_educativo_padre",
    "Mother's occupation": "ocupacion_madre",
    "Father's occupation": "ocupacion_padre",
    "Admission grade": "nota_admision",
    "Displaced": "desplazado",
    "Educational special needs": "necesidades_especiales",
    "Debtor": "deudor",
    "Tuition fees up to date": "pagos_al_dia",
    "Gender": "genero",
    "Scholarship holder": "becado",
    "Age at enrollment": "edad_ingreso",
    "International": "internacional",
    "Curricular units 1st sem (credited)": "convalidadas_1s",
    "Curricular units 1st sem (enrolled)": "inscritas_1s",
    "Curricular units 1st sem (evaluations)": "evaluaciones_1s",
    "Curricular units 1st sem (approved)": "aprobadas_1s",
    "Curricular units 1st sem (grade)": "nota_1s",
    "Curricular units 1st sem (without evaluations)": "sin_evaluacion_1s",
    "Curricular units 2nd sem (credited)": "convalidadas_2s",
    "Curricular units 2nd sem (enrolled)": "inscritas_2s",
    "Curricular units 2nd sem (evaluations)": "evaluaciones_2s",
    "Curricular units 2nd sem (approved)": "aprobadas_2s",
    "Curricular units 2nd sem (grade)": "nota_2s",
    "Curricular units 2nd sem (without evaluations)": "sin_evaluacion_2s",
    "Unemployment rate": "desempleo",
    "Inflation rate": "inflacion",
    "GDP": "pib",
    "Target": "objetivo",
}

# Encabezados de la versión traducida al español, por si el usuario sube esa versión del CSV.
ALIAS_ES = dict(zip([
    "Estado civil", "Modo de solicitud", "Orden de solicitud", "Curso", "Asistencia diurna/vespertina",
    "Calificación previa", "Calificación previa (nota)", "Nacionalidad", "Calificación de la madre",
    "Calificación del padre", "Ocupación de la madre", "Ocupación del padre", "Grado de admisión",
    "Desplazado", "Necesidades educativas especiales", "Deudor", "Cuotas de matrícula al día", "Género",
    "Becario", "Edad al momento de la inscripción", "Internacional",
    "Unidades curriculares 1er semestre (acreditadas)", "Unidades curriculares 1er semestre (inscritas)",
    "Unidades curriculares 1er semestre (evaluaciones)", "Unidades curriculares 1er semestre (aprobadas)",
    "Unidades curriculares 1er semestre (nota)", "Unidades curriculares 1er semestre (sin evaluaciones)",
    "Unidades curriculares 2do semestre (acreditadas)", "Unidades curriculares 2do semestre (inscritas)",
    "Unidades curriculares 2do semestre (evaluaciones)", "Unidades curriculares 2do semestre (aprobadas)",
    "Currículo Unidades del 2.º semestre (calificación)", "Unidades curriculares del 2.º semestre (sin evaluaciones)",
    "Tasa de desempleo", "Tasa de inflación", "PIB", "Objetivo",
], COLUMNAS.values()))

# PASO 2- ANONIMIZACIÓN · Columnas con datos personales: si un CSV las trae, se eliminan antes de guardar nada.
PERSONALES = ("nombre", "apellido", "dni", "documento", "correo", "email", "telefono", "teléfono",
              "celular", "direccion", "dirección", "codigo", "código", "id")

# PASO 3-VALIDACIÓN  · Reglas de validación.
BINARIAS = ["turno", "desplazado", "necesidades_especiales", "deudor", "pagos_al_dia", "genero",
            "becado", "internacional"]                                        # solo pueden valer 0 o 1
CON_CATALOGO = {"estado_civil": "estado_civil", "modalidad_ingreso": "modalidad_ingreso",
                "carrera": "carrera", "formacion_previa": "formacion_previa", "nacionalidad": "nacionalidad",
                "nivel_educativo_madre": "nivel_educativo_padres", "nivel_educativo_padre": "nivel_educativo_padres",
                "ocupacion_madre": "ocupacion_padres", "ocupacion_padre": "ocupacion_padres"}  # columna → hoja del catálogo
RANGOS = {"nota_formacion_previa": (0, 200), "nota_admision": (0, 200), "edad_ingreso": (15, 80),
          "orden_preferencia": (0, 9), "nota_1s": (0, 20), "nota_2s": (0, 20)}  # mínimo y máximo posibles

# PASO 4 -IMPUTACIÓN · Imputación: las continuas se completan con la mediana; el resto (códigos, sí/no) con la moda.
CONTINUAS = ["nota_formacion_previa", "nota_admision", "edad_ingreso", "nota_1s", "nota_2s",
             "desempleo", "inflacion", "pib"]

# PASO 5 · Columnas donde se buscan atípicos. Las notas del semestre no: sus ceros son reales (no rindió).
CON_ATIPICOS = ["nota_formacion_previa", "nota_admision", "edad_ingreso"]

# PASO 6 · Cómo se reparten las columnas en tablas.
CAMPOS_SEMESTRE = ["convalidadas", "inscritas", "evaluaciones", "aprobadas", "nota", "sin_evaluacion"]
PERSONALES_ESTUDIANTE = ["estado_civil", "modalidad_ingreso", "orden_preferencia", "carrera", "turno",
                         "formacion_previa", "nota_formacion_previa", "nacionalidad", "nivel_educativo_madre",
                         "nivel_educativo_padre", "ocupacion_madre", "ocupacion_padre", "nota_admision",
                         "desplazado", "necesidades_especiales", "deudor", "pagos_al_dia", "genero", "becado",
                         "edad_ingreso", "internacional"]

# PASO 8 · Lo único que verá el modelo: sin 2º semestre (fuga temporal) ni datos sensibles (ética).
SENSIBLES = ["nacionalidad", "necesidades_especiales", "genero", "internacional"]
VARIABLES_MODELO = [c for c in PERSONALES_ESTUDIANTE if c not in SENSIBLES] + \
                   [f"{c}_1s" for c in CAMPOS_SEMESTRE] + ["desempleo", "inflacion", "pib"]


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 3 · CATÁLOGOS: qué significa cada código numérico del dataset (ej. carrera 9500 = Enfermería)
# Fuente: documentación oficial del dataset UCI 697 (Realinho et al., 2022). Traducción propia.
# ══════════════════════════════════════════════════════════════════════════════════════════════════

ESTADO_CIVIL = {1: "Soltero(a)", 2: "Casado(a)", 3: "Viudo(a)", 4: "Divorciado(a)",
                5: "Unión de hecho", 6: "Separado(a) legalmente"}

MODALIDAD_INGRESO = {
    1: "1ª fase - contingente general", 2: "Ordenanza n.º 612/93",
    5: "1ª fase - contingente especial (Azores)", 7: "Titulados de otros cursos superiores",
    10: "Ordenanza n.º 854-B/99", 15: "Estudiante internacional (licenciatura)",
    16: "1ª fase - contingente especial (Madeira)", 17: "2ª fase - contingente general",
    18: "3ª fase - contingente general", 26: "Ordenanza n.º 533-A/99 b2 (plan distinto)",
    27: "Ordenanza n.º 533-A/99 b3 (otra institución)", 39: "Mayores de 23 años",
    42: "Traslado", 43: "Cambio de carrera", 44: "Diploma de especialización tecnológica",
    51: "Cambio de institución/carrera", 53: "Diploma de ciclo corto",
    57: "Cambio de institución/carrera (internacional)",
}

CARRERA = {
    33: "Tecnologías de producción de biocombustibles", 171: "Diseño de animación y multimedia",
    8014: "Servicio social (nocturno)", 9003: "Agronomía", 9070: "Diseño de comunicación",
    9085: "Enfermería veterinaria", 9119: "Ingeniería informática", 9130: "Equinocultura",
    9147: "Administración", 9238: "Servicio social", 9254: "Turismo", 9500: "Enfermería",
    9556: "Higiene oral", 9670: "Gestión de publicidad y marketing",
    9773: "Periodismo y comunicación", 9853: "Educación básica",
    9991: "Administración (nocturno)",
}

TURNO = {1: "Diurno", 0: "Nocturno"}

FORMACION_PREVIA = {
    1: "Secundaria completa", 2: "Superior - bachiller", 3: "Superior - licenciatura",
    4: "Superior - maestría", 5: "Superior - doctorado", 6: "Estudios superiores sin terminar",
    9: "12º año incompleto", 10: "11º año incompleto", 12: "Otro - 11º año", 14: "10º año",
    15: "10º año incompleto", 19: "Educación básica 3er ciclo", 38: "Educación básica 2º ciclo",
    39: "Curso de especialización tecnológica", 40: "Superior - licenciatura (1er ciclo)",
    42: "Curso técnico superior profesional", 43: "Superior - maestría (2º ciclo)",
}

NACIONALIDAD = {
    1: "Portuguesa", 2: "Alemana", 6: "Española", 11: "Italiana", 13: "Neerlandesa",
    14: "Inglesa", 17: "Lituana", 21: "Angoleña", 22: "Caboverdiana", 24: "Guineana",
    25: "Mozambiqueña", 26: "Santotomense", 32: "Turca", 41: "Brasileña", 62: "Rumana",
    100: "Moldava", 101: "Mexicana", 103: "Ucraniana", 105: "Rusa", 108: "Cubana",
    109: "Colombiana",
}

NIVEL_EDUCATIVO_PADRES = {
    1: "Secundaria completa (12º año)", 2: "Superior - bachiller", 3: "Superior - licenciatura",
    4: "Superior - maestría", 5: "Superior - doctorado", 6: "Estudios superiores sin terminar",
    9: "12º año incompleto", 10: "11º año incompleto", 11: "7º año (antiguo)",
    12: "Otro - 11º año", 13: "2º año complementario de secundaria", 14: "10º año",
    18: "Curso general de comercio", 19: "Educación básica 3er ciclo",
    20: "Curso complementario de secundaria", 22: "Curso técnico-profesional",
    25: "Curso complementario de secundaria incompleto", 26: "7º año de escolaridad",
    27: "2º ciclo del curso general de secundaria", 29: "9º año incompleto", 30: "8º año",
    31: "Curso general de administración y comercio",
    33: "Curso complementario de contabilidad y administración", 34: "Desconocido",
    35: "No sabe leer ni escribir", 36: "Sabe leer sin tener 4º año",
    37: "Educación básica 1er ciclo", 38: "Educación básica 2º ciclo",
    39: "Curso de especialización tecnológica", 40: "Superior - licenciatura (1er ciclo)",
    41: "Curso de estudios superiores especializados", 42: "Curso técnico superior profesional",
    43: "Superior - maestría (2º ciclo)", 44: "Superior - doctorado (3er ciclo)",
}

OCUPACION_PADRES = {
    0: "Estudiante", 1: "Directivos y poder legislativo/ejecutivo",
    2: "Especialistas en actividades intelectuales y científicas", 3: "Técnicos de nivel intermedio",
    4: "Personal administrativo", 5: "Servicios personales, seguridad y vendedores",
    6: "Agricultores y trabajadores calificados del agro, pesca y bosques",
    7: "Trabajadores calificados de industria y construcción",
    8: "Operadores de instalaciones y máquinas", 9: "Trabajadores no calificados",
    10: "Fuerzas armadas", 90: "Otra situación", 99: "Sin dato",
    101: "Oficiales de las fuerzas armadas", 102: "Sargentos de las fuerzas armadas",
    103: "Otro personal de las fuerzas armadas",
    112: "Directores de servicios administrativos y comerciales",
    114: "Directores de hotelería, restauración y comercio",
    121: "Especialistas en ciencias físicas, matemáticas e ingeniería",
    122: "Profesionales de la salud", 123: "Docentes",
    124: "Especialistas en finanzas, contabilidad y administración",
    125: "Especialistas en tecnologías de la información",
    131: "Técnicos intermedios de ciencias e ingeniería",
    132: "Técnicos intermedios de salud",
    134: "Técnicos intermedios jurídicos, sociales, deportivos y culturales",
    135: "Técnicos en tecnologías de la información",
    141: "Oficinistas, secretarios y procesamiento de datos",
    143: "Operadores de datos, contabilidad, estadística y finanzas",
    144: "Otro personal de apoyo administrativo", 151: "Trabajadores de servicios personales",
    152: "Vendedores", 153: "Trabajadores de cuidado personal",
    154: "Personal de protección y seguridad", 161: "Agricultores orientados al mercado",
    163: "Agricultores de subsistencia",
    171: "Trabajadores calificados de construcción (excepto electricistas)",
    172: "Trabajadores calificados de metalurgia",
    173: "Artesanos, joyeros e impresión de precisión",
    174: "Trabajadores calificados de electricidad y electrónica",
    175: "Trabajadores de alimentos, madera y confección",
    181: "Operadores de plantas y máquinas fijas", 182: "Trabajadores de ensamblaje",
    183: "Conductores y operadores de equipos móviles", 191: "Trabajadores de limpieza",
    192: "No calificados del agro, ganadería, pesca y bosques",
    193: "No calificados de minería, construcción, industria y transporte",
    194: "Ayudantes de preparación de comidas", 195: "Vendedores ambulantes",
}

GENERO = {1: "Masculino", 0: "Femenino"}

# Cada catálogo es una hoja de data/raw/catalogos.xlsx.
CATALOGOS = {
    "estado_civil": ESTADO_CIVIL, "modalidad_ingreso": MODALIDAD_INGRESO, "carrera": CARRERA,
    "turno": TURNO, "formacion_previa": FORMACION_PREVIA, "nacionalidad": NACIONALIDAD,
    "nivel_educativo_padres": NIVEL_EDUCATIVO_PADRES, "ocupacion_padres": OCUPACION_PADRES,
    "genero": GENERO,
}


def crear_catalogos() -> None:
    """Genera data/raw/catalogos.xlsx con una hoja por catálogo (columnas: codigo, descripcion)."""
    destino = RAW / "catalogos.xlsx"
    RAW.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(destino) as excel:
        for hoja, tabla in CATALOGOS.items():
            pd.DataFrame({"codigo": list(tabla), "descripcion": list(tabla.values())}) \
                .to_excel(excel, sheet_name=hoja, index=False)
        pd.DataFrame({"fuente": [
            "UCI Machine Learning Repository, dataset 697",
            "https://archive.ics.uci.edu/dataset/697",
            "Realinho et al. (2022), Data 7(11):146. Traducción al español propia.",
        ]}).to_excel(excel, sheet_name="fuente", index=False)
    print(f"Catálogos guardados en {destino}")


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 4 · FUNCIONES DE CADA PASO
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# ── PASO 1 · Leer ─────────────────────────────────────────────────────────────────────────────────
def leer_raw() -> pd.DataFrame:
    """Lee el primer CSV de data/raw/. Detecta solo si está separado por comas o por punto y coma."""
    archivos = sorted(RAW.glob("*.csv"))
    if not archivos:
        raise FileNotFoundError("No hay ningún CSV en data/raw/.")
    datos = pd.read_csv(archivos[0], sep=None, engine="python", encoding="utf-8-sig")
    datos.columns = [c.strip() for c in datos.columns]
    return datos


# ── PASO 2 · Anonimizar ───────────────────────────────────────────────────────────────────────────
def anonimizar(datos: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Borra columnas con datos personales (nombre, DNI, correo…) que no sean del dataset."""
    personales = [c for c in datos.columns
                  if c not in COLUMNAS and c not in ALIAS_ES and c.lower() in PERSONALES]
    return datos.drop(columns=personales), personales


# ── PASO 3 · Validar ──────────────────────────────────────────────────────────────────────────────
def validar(datos: pd.DataFrame, catalogos: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa las filas válidas de las rechazadas, guardando el motivo de cada rechazo.
    Los vacíos NO se rechazan (se completan en el PASO 4): solo valores imposibles o sin Objetivo."""
    motivos = pd.Series("", index=datos.index)

    def marcar(filtro, texto):
        motivos[filtro & (motivos == "")] = texto      # cada fila guarda solo su primer motivo

    marcar(datos["objetivo"].isna(), "Objetivo vacío: no se puede entrenar")
    for col in BINARIAS:
        marcar(datos[col].notna() & ~datos[col].isin([0, 1]), f"{col} debe ser 0 o 1")
    for col, hoja in CON_CATALOGO.items():
        marcar(datos[col].notna() & ~datos[col].isin(catalogos[hoja]["codigo"]), f"{col}: código desconocido")
    for col, (minimo, maximo) in RANGOS.items():
        marcar(datos[col].notna() & ~datos[col].between(minimo, maximo), f"{col} fuera de rango ({minimo}-{maximo})")
    for s in ("1s", "2s"):
        marcar(datos[f"aprobadas_{s}"] > datos[f"inscritas_{s}"], f"Aprobadas > inscritas ({s})")
    marcar(~datos["objetivo"].isin(TRADUCCION_OBJETIVO), "Objetivo no reconocido")
    marcar(datos.duplicated(), "Fila duplicada")

    rechazados = datos[motivos != ""].assign(motivo=motivos[motivos != ""])
    return datos[motivos == ""].copy(), rechazados


# ── PASO 4 · Imputar ──────────────────────────────────────────────────────────────────────────────
def imputar(datos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Completa los vacíos: mediana en variables continuas (no la mueve un valor extremo), moda en el resto.
    Devuelve también un registro de qué se completó y con qué valor."""
    datos, registro = datos.copy(), []
    for col in datos.columns[datos.isna().any()]:
        continua = col in CONTINUAS
        valor = datos[col].median() if continua else datos[col].mode().iloc[0]
        registro.append({"columna": col, "valores_imputados": int(datos[col].isna().sum()),
                         "metodo": "Mediana" if continua else "Moda (valor más frecuente)", "valor_usado": valor})
        datos[col] = datos[col].fillna(valor)
    return datos, pd.DataFrame(registro, columns=["columna", "valores_imputados", "metodo", "valor_usado"])


# ── PASO 5 · Atípicos ─────────────────────────────────────────────────────────────────────────────
def detectar_atipicos(datos: pd.DataFrame) -> pd.DataFrame:
    """Método IQR: es atípico lo que está fuera de [Q1 − 1,5·IQR, Q3 + 1,5·IQR].
    No se borran (son alumnos reales, p. ej. mayores de 23 años): en el PASO 8 se limitan a esos bordes
    solo en la tabla del modelo (winsorización)."""
    filas = []
    for col in CON_ATIPICOS:
        q1, q3 = datos[col].quantile([0.25, 0.75])
        inferior, superior = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        fuera = ~datos[col].between(inferior, superior)
        filas.append({"columna": col, "q1": q1, "q3": q3, "limite_inferior": inferior, "limite_superior": superior,
                      "alumnos_atipicos": int(fuera.sum()), "porcentaje": round(float(fuera.mean()) * 100, 1),
                      "tratamiento": "Limitado a los bordes solo en dataset_modelo; el valor real se conserva en estudiantes"})
    return pd.DataFrame(filas)


# ── PASO 6 · Separar en tablas ────────────────────────────────────────────────────────────────────
def tabla_contexto(datos: pd.DataFrame) -> pd.DataFrame:
    """Desempleo, inflación y PIB: solo hay 10 combinaciones (una por año de ingreso). Se guardan una vez."""
    contexto = datos[["desempleo", "inflacion", "pib"]].drop_duplicates() \
        .sort_values(["desempleo", "inflacion", "pib"]).reset_index(drop=True)
    contexto.insert(0, "id_contexto", range(1, len(contexto) + 1))
    return contexto


def traducir(datos: pd.DataFrame, catalogos: dict) -> pd.DataFrame:
    """Reemplaza los códigos por su significado (9500 → Enfermería) y los 0/1 por Sí/No."""
    legible = datos.copy()
    for col, hoja in CON_CATALOGO.items():
        legible[col] = legible[col].map(dict(zip(catalogos[hoja]["codigo"], catalogos[hoja]["descripcion"])))
    legible["turno"] = legible["turno"].map({1: "Diurno", 0: "Nocturno"})
    legible["genero"] = legible["genero"].map({1: "Masculino", 0: "Femenino"})
    for col in ["desplazado", "necesidades_especiales", "deudor", "pagos_al_dia", "becado", "internacional"]:
        legible[col] = legible[col].map({1: "Sí", 0: "No"})
    return legible


def tabla_rendimiento(datos: pd.DataFrame) -> pd.DataFrame:
    """Las 12 columnas de semestre (6 del 1º + 6 del 2º) pasan a 2 filas por alumno, una por semestre."""
    por_semestre = [
        datos[["id_anonimo"] + [f"{c}_{s}" for c in CAMPOS_SEMESTRE]]
        .set_axis(["id_anonimo"] + CAMPOS_SEMESTRE, axis=1).assign(semestre=n)
        for n, s in ((1, "1s"), (2, "2s"))
    ]
    return pd.concat(por_semestre).sort_values(["id_anonimo", "semestre"])[["id_anonimo", "semestre"] + CAMPOS_SEMESTRE]


# ── PASO 7 · Estado académico ─────────────────────────────────────────────────────────────────────
def estado_semestre(inscritas: float, evaluaciones: float, aprobadas: float) -> str:
    """Clasifica un semestre según cuántos cursos inscribió, rindió y aprobó. Lo usan también las reglas
    de negocio de analisis.py."""
    if inscritas == 0:
        return SIN_CARGA
    if evaluaciones == 0:
        return SIN_RENDIR
    if aprobadas == 0:
        return SIN_APROBAR
    if aprobadas / inscritas < 0.5:
        return REZAGO
    return REGULAR


def tabla_estado(datos: pd.DataFrame, estudiantes: pd.DataFrame) -> pd.DataFrame:
    """Estado de cada semestre + si tiene riesgo económico + si sus datos académicos están completos."""
    return pd.DataFrame({
        "id_anonimo": datos["id_anonimo"],
        "carrera": estudiantes["carrera"],
        "estado_1s": [estado_semestre(*f) for f in datos[["inscritas_1s", "evaluaciones_1s", "aprobadas_1s"]].values],
        "estado_2s": [estado_semestre(*f) for f in datos[["inscritas_2s", "evaluaciones_2s", "aprobadas_2s"]].values],
        "riesgo_economico": np.where((datos["deudor"] == 1) | (datos["pagos_al_dia"] == 0), "Sí", "No"),
        "datos_completos": np.where(datos["inscritas_1s"] > 0, "Sí", "No"),
        "clase_real": datos["clase_real"],
    })


# ── PASO 8 · Tabla del modelo ─────────────────────────────────────────────────────────────────────
def agregar_derivadas(datos: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering: indicadores del 1er semestre más fáciles de interpretar que los conteos.
    También la usa app.py (pantalla Evaluar alumno) para recalcularlos al simular cambios."""
    datos = datos.copy()
    inscritas = datos["inscritas_1s"].replace(0, np.nan)
    datos["tasa_aprobacion_1s"] = (datos["aprobadas_1s"] / inscritas).fillna(0).round(4)     # % de cursos aprobados
    datos["tasa_evaluacion_1s"] = (datos["evaluaciones_1s"] / inscritas).fillna(0).round(4)  # evaluaciones por curso
    datos["sin_carga_1s"] = (datos["inscritas_1s"] == 0).astype(int)                          # 0 cursos inscritos
    datos["riesgo_economico"] = ((datos["deudor"] == 1) | (datos["pagos_al_dia"] == 0)).astype(int)
    return datos


def tabla_modelo(datos: pd.DataFrame, atipicos: pd.DataFrame) -> pd.DataFrame:
    """Solo las 26 variables permitidas + las derivadas, con los atípicos limitados a los bordes del IQR."""
    modelo = agregar_derivadas(datos[["id_anonimo"] + VARIABLES_MODELO])
    for _, limite in atipicos.iterrows():
        modelo[limite["columna"]] = modelo[limite["columna"]].clip(limite["limite_inferior"], limite["limite_superior"])
    modelo["clase_real"] = datos["clase_real"]
    return modelo


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 5 · PROCESO COMPLETO (lo que se ejecuta al pulsar "Procesar archivos")
# ══════════════════════════════════════════════════════════════════════════════════════════════════
def ejecutar(progreso=None) -> dict:
    """Corre los 9 pasos en orden. progreso(texto, porcentaje) es opcional: la app lo usa para su barra."""
    avisar = progreso or (lambda texto, pct: print(f"[{pct:3d}%] {texto}"))

    # PASO 1 · Leer el CSV y los catálogos (si no existen, se crean).
    avisar("Leyendo archivos…", 5)
    datos = leer_raw()
    if not (RAW / "catalogos.xlsx").exists():
        crear_catalogos()
    catalogos = pd.read_excel(RAW / "catalogos.xlsx", sheet_name=None)
    filas_leidas = len(datos)

    # PASO 2 · Anonimizar y poner los nombres de columnas en español.
    avisar("Anonimizando…", 15)
    datos, eliminadas = anonimizar(datos)
    datos = datos.rename(columns={**COLUMNAS, **ALIAS_ES})
    faltantes = [c for c in COLUMNAS.values() if c not in datos.columns]
    if faltantes:
        raise ValueError(f"Al archivo le faltan {len(faltantes)} columnas: {', '.join(faltantes)}")
    datos = datos[list(COLUMNAS.values())]

    # PASO 3 · Validar, PASO 4 · Imputar y PASO 5 · Atípicos.
    avisar("Validando datos…", 30)
    datos, rechazados = validar(datos, catalogos)
    datos, imputaciones = imputar(datos.reset_index(drop=True))
    atipicos = detectar_atipicos(datos)

    # Cada alumno recibe un código anónimo y su clase real en español.
    datos.insert(0, "id_anonimo", [f"EST-{i:05d}" for i in range(1, len(datos) + 1)])
    datos["clase_real"] = datos.pop("objetivo").map(TRADUCCION_OBJETIVO)

    # PASO 6 · Separar en tablas: contexto económico, estudiantes (legible) y rendimiento por semestre.
    avisar("Consolidando tablas…", 50)
    contexto = tabla_contexto(datos)
    datos = datos.merge(contexto, on=["desempleo", "inflacion", "pib"], how="left")
    estudiantes = traducir(datos[["id_anonimo"] + PERSONALES_ESTUDIANTE + ["id_contexto", "clase_real"]], catalogos)
    rendimiento = tabla_rendimiento(datos)

    # PASO 7 · Estado académico de cada semestre.
    avisar("Calculando estado académico…", 70)
    estado = tabla_estado(datos, estudiantes)

    # PASO 8 · Tabla que usará el modelo.
    avisar("Preparando datos para el modelo…", 85)
    modelo = tabla_modelo(datos, atipicos)

    # PASO 9 · Guardar las 8 hojas en data/clean/estudiantes_limpios.xlsx.
    avisar("Guardando datos limpios…", 95)
    CLEAN.mkdir(parents=True, exist_ok=True)
    hojas = {"estudiantes": estudiantes, "rendimiento_semestral": rendimiento, "contexto_economico": contexto,
             "estado_academico": estado, "dataset_modelo": modelo, "rechazados": rechazados,
             "imputaciones": imputaciones, "atipicos": atipicos}
    with pd.ExcelWriter(ARCHIVO_CLEAN) as excel:
        for nombre, tabla in hojas.items():
            tabla.to_excel(excel, sheet_name=nombre, index=False)

    # Resumen que muestra la app ("¡Limpieza completada!").
    resumen = {"filas_leidas": filas_leidas, "filas_validas": len(datos), "rechazados": len(rechazados),
               "tablas": len(hojas), "columnas_personales_eliminadas": eliminadas,
               "datos_incompletos": int((estado["datos_completos"] == "No").sum()),
               "valores_imputados": int(imputaciones["valores_imputados"].sum()),
               "valores_atipicos": int(atipicos["alumnos_atipicos"].sum())}
    avisar("¡Limpieza completada!", 100)
    return resumen


if __name__ == "__main__":
    print(ejecutar())
