"""
app.py · INTERFAZ (Streamlit)
=============================
Lo que ve el usuario. No calcula nada por sí misma: llama a main.py y analisis.py y muestra lo que generan.
Es el equivalente al app.py del video.

    Usuario ──► app.py ──► (botón "Procesar archivos") ──► main.py ──► analisis.py ──► app.py muestra resultados

Partes:
    PARTE 1. Configuración (rutas, colores, estilo)
    PARTE 2. Login y bitácora (usuarios en SQLite, contraseñas con bcrypt)
    PARTE 3. Sesión y menú lateral
    PARTE 4. Diseño: formatos y componentes (tarjetas, gráficos)
    PARTE 5. Lectura de resultados
    PARTE 6. Procesar archivos (llama a main.py y analisis.py)
    PARTE 7. Pantallas: Inicio · Estudiantes · Carreras · Evaluar alumno · Análisis · Datos · Usuarios
    PARTE 8. Inicio de la app: login y menú según el rol

Uso:  streamlit run app.py   →  http://<servidor>:8501
"""
import json
import shutil
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

import bcrypt
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analisis
import experimento_svm_genetico as experimento
import main


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 1 · CONFIGURACIÓN
# Rutas de los resultados, colores del diseño (los mismos de limagas) y estilo de la página.
# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Rutas: los archivos que genera analisis.py y que la app muestra.
RAIZ = Path(__file__).parent
MINUTOS_SESION = 30                     # la sesión se cierra tras 30 minutos sin actividad
PRED = analisis.RESULTADOS / "predicciones.xlsx"
METRICAS = analisis.RESULTADOS / "metricas_modelos.xlsx"
AUDITORIA = analisis.RESULTADOS / "auditoria_etica.xlsx"
# Copia de seguridad del modelo "de fábrica" (Random Forest con hiperparámetros fijos), para poder
# volver a él en un clic después de probar SVM/algoritmo genético desde la pantalla de comparación.
BACKUP_METRICAS = analisis.RESULTADOS / "metricas_modelos_original.xlsx"
BACKUP_MODELO = analisis.MODELOS / "modelo_temprano_original.joblib"
BACKUP_RESUMEN = analisis.RESULTADOS / "resumen_original.json"

# Paleta elegante y viva de riesgo estudiantil: índigo vivo como marca, celeste de acento y un semáforo con
# significado: naranja coral = abandono / riesgo alto · dorado = matrícula continua / riesgo medio ·
# celeste = graduación / riesgo bajo. Los mismos colores están en estilos.css.
COLORES = {"marca": "#4f46e5", "marca_oscuro": "#3730a3", "acento": "#0ea5e9", "abandono": "#f2643d",
           "continua": "#f5b301", "graduacion": "#0ea5e9", "revisar": "#94a3b8", "texto": "#18181b", "suave": "#71717a"}
PALETA = [COLORES["marca"], COLORES["acento"], COLORES["continua"], COLORES["abandono"], "#64748b"]
COLOR_CLASE = {main.ABANDONO: COLORES["abandono"], main.CONTINUA: COLORES["continua"],
               main.GRADUACION: COLORES["graduacion"], analisis.REVISAR: COLORES["revisar"]}
# Mismo color para "riesgo alto" y "Abandono" (y así con medio/continua y bajo/graduación): un solo semáforo.
ETIQUETA_RIESGO = {"Alto": "etq-alto", "Medio": "etq-medio", "Bajo": "etq-bajo"}
DEGRADADOS = {"indigo": "linear-gradient(135deg,#818cf8,#4338ca)", "violeta": "linear-gradient(135deg,#c4b5fd,#7c3aed)",
              "celeste": "linear-gradient(135deg,#7dd3fc,#0284c7)", "naranja": "linear-gradient(135deg,#fdba74,#ea580c)",
              "dorado": "linear-gradient(135deg,#fde68a,#d97706)", "gris": "linear-gradient(135deg,#cbd5e1,#64748b)"}

# Íconos de línea (estilo Feather, licencia MIT) para las tarjetas: más limpios que los emojis.
ICONOS = {
    "objetivo": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "campana": '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/>',
    "lupa": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "actividad": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "usuario_x": '<path d="M16 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="8.5" cy="7" r="4"/>'
                 '<line x1="18" y1="8" x2="23" y2="13"/><line x1="23" y1="8" x2="18" y2="13"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "archivo": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>',
    "x_circulo": '<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>',
    "lapiz": '<path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/>',
    "alerta": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
              '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "tendencia": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
}

# Título de la pestaña del navegador, pantalla ancha y la hoja de estilos (estilos.css).
st.set_page_config(page_title="Riesgo Académico", page_icon="🎓", layout="wide")
st.markdown(f"<style>{(RAIZ / 'estilos.css').read_text()}</style>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 2 · LOGIN Y BITÁCORA
# Usuarios y acciones en data/sistema.db (SQLite). Las contraseñas se guardan cifradas con bcrypt.
# Roles: admin (todo + usuarios), analista (datos y modelos), tutor (consulta estudiantes).
# ══════════════════════════════════════════════════════════════════════════════════════════════════
BD = RAIZ / "data" / "sistema.db"
ROLES = ("admin", "analista", "tutor")


def _conexion() -> sqlite3.Connection:
    """Abre la base data/sistema.db y crea las tablas usuarios y bitacora si no existen."""
    BD.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(BD)
    con.row_factory = sqlite3.Row
    con.executescript("""
        CREATE TABLE IF NOT EXISTS usuarios (
            id INTEGER PRIMARY KEY, usuario TEXT UNIQUE NOT NULL, nombre TEXT NOT NULL,
            password_hash TEXT NOT NULL, rol TEXT NOT NULL, activo INTEGER NOT NULL DEFAULT 1,
            creado_en TEXT NOT NULL DEFAULT (datetime('now', 'localtime')));
        CREATE TABLE IF NOT EXISTS bitacora (
            id INTEGER PRIMARY KEY, usuario TEXT, accion TEXT NOT NULL, detalle TEXT,
            fecha TEXT NOT NULL DEFAULT (datetime('now', 'localtime')));
    """)
    return con


def verificar_usuario(usuario: str, password: str) -> dict | None:
    """Devuelve el usuario si la contraseña es correcta y está activo; si no, None."""
    with _conexion() as con:
        fila = con.execute("SELECT * FROM usuarios WHERE usuario = ? AND activo = 1", (usuario.strip(),)).fetchone()
    if fila and bcrypt.checkpw(password.encode(), fila["password_hash"].encode()):
        return {"usuario": fila["usuario"], "nombre": fila["nombre"], "rol": fila["rol"]}
    return None


def crear_usuario(usuario: str, nombre: str, rol: str, password: str) -> None:
    """Crea un usuario con la contraseña cifrada (bcrypt)."""
    if rol not in ROLES:
        raise ValueError(f"Rol inválido: {rol}")
    if len(password) < 8:
        raise ValueError("La contraseña debe tener al menos 8 caracteres.")
    clave = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    with _conexion() as con:
        con.execute("INSERT INTO usuarios (usuario, nombre, password_hash, rol) VALUES (?, ?, ?, ?)",
                    (usuario.strip(), nombre.strip(), clave, rol))


def listar_usuarios() -> list[dict]:
    """Todas las cuentas del sistema."""
    with _conexion() as con:
        return [dict(f) for f in con.execute("SELECT id, usuario, nombre, rol, activo, creado_en FROM usuarios ORDER BY id")]


def cambiar_estado_usuario(usuario: str, activo: bool) -> None:
    """Activa o desactiva una cuenta."""
    with _conexion() as con:
        con.execute("UPDATE usuarios SET activo = ? WHERE usuario = ?", (int(activo), usuario))


def registrar(usuario: str | None, accion: str, detalle: str = "") -> None:
    """Anota una acción en la bitácora (quién, qué y cuándo)."""
    with _conexion() as con:
        con.execute("INSERT INTO bitacora (usuario, accion, detalle) VALUES (?, ?, ?)", (usuario, accion, detalle))


def leer_bitacora(limite: int = 200) -> list[dict]:
    """Últimas acciones registradas."""
    with _conexion() as con:
        return [dict(f) for f in con.execute("SELECT fecha, usuario, accion, detalle FROM bitacora ORDER BY id DESC LIMIT ?", (limite,))]


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 3 · SESIÓN Y MENÚ LATERAL
# ══════════════════════════════════════════════════════════════════════════════════════════════════


def usuario() -> dict | None:
    """Usuario conectado; cierra la sesión si pasaron 30 minutos sin actividad."""
    datos = st.session_state.get("usuario")
    if datos and time.time() - st.session_state.get("ultima_actividad", 0) > MINUTOS_SESION * 60:
        registrar(datos["usuario"], "Sesión expirada")
        st.session_state.clear()
        return None
    if datos:
        st.session_state["ultima_actividad"] = time.time()
    return datos


def pantalla_login() -> None:
    """Pantalla de ingreso: fondo degradado (como las cabeceras), logo y nombre arriba, formulario centrado.
    El degradado se inyecta aquí (no en estilos.css) porque debe desaparecer al iniciar sesión, cuando esta
    función deja de llamarse y el resto del sistema vuelve a su fondo gris claro normal."""
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl']{display:none}"
                "[data-testid='stAppViewContainer'],[data-testid='stMain']{background:linear-gradient(165deg,"
                "#4f46e5 0%,#7c3aed 42%,#0ea5e9 72%,#0f172a 100%) !important;background-attachment:fixed !important}"
                "</style>", unsafe_allow_html=True)
    _, centro, _ = st.columns([1, 1.1, 1])
    with centro:
        st.markdown('<div class="login-cabecera"><div class="marca-logo">🎓</div><h2>Riesgo Académico</h2>'
                    '<p>Predicción de deserción con Machine Learning</p></div>', unsafe_allow_html=True)
        with st.form("login"):
            nombre = st.text_input("Usuario")
            clave = st.text_input("Contraseña", type="password")
            if st.form_submit_button("Ingresar", width="stretch"):
                datos = verificar_usuario(nombre, clave)
                if datos:
                    st.session_state.update(usuario=datos, ultima_actividad=time.time())
                    registrar(datos["usuario"], "Inicio de sesión")
                    st.rerun()
                registrar(nombre, "Intento de ingreso fallido")
                st.error("Usuario o contraseña incorrectos.")


def barra_lateral(datos: dict) -> None:
    """Logo, usuario conectado y botón de cerrar sesión en el menú lateral."""
    iniciales = "".join(p[0] for p in datos["nombre"].split()[:2]).upper()
    st.logo(str(RAIZ / "logo.svg"), size="large")
    with st.sidebar:
        st.markdown(f'<div class="perfil"><div class="avatar">{iniciales}</div><div><div class="perfil-nombre">'
                    f'{datos["nombre"]}</div><div class="perfil-rol">{datos["rol"]}</div></div></div>',
                    unsafe_allow_html=True)
        if st.button("Cerrar sesión", icon=":material/logout:", width="stretch"):
            registrar(datos["usuario"], "Cierre de sesión")
            st.session_state.clear()
            st.rerun()


def puede_procesar() -> bool:
    """Solo admin y analista pueden subir y procesar archivos."""
    return st.session_state["usuario"]["rol"] in ("admin", "analista")


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 4 · DISEÑO: formatos y componentes que usan todas las pantallas
# ══════════════════════════════════════════════════════════════════════════════════════════════════


def num(n) -> str:
    """Número con espacio de miles: 4424 → "4 424"."""
    return f"{int(round(n)):,}".replace(",", " ")


def pct(x, decimales=1) -> str:
    """Porcentaje con coma decimal: 0.768 → "76,8 %"."""
    return f"{x * 100:.{decimales}f} %".replace(".", ",")


def dec(x, decimales=3) -> str:
    """Decimal con coma: 0.662 → "0,662"."""
    return f"{x:.{decimales}f}".replace(".", ",")


def tarjeta(titulo, valor, unidad, detalle, icono, color="violeta") -> str:
    """HTML de una tarjeta KPI tipo "mosaico" (Magnific): cuadro de color grande a la izquierda (degradado Argon)
    y a la derecha título, cifra y detalle."""
    if icono in ICONOS:
        icono = (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
                 f'stroke-linejoin="round">{ICONOS[icono]}</svg>')
    return (f'<div class="tarjeta"><div class="t-icono" style="background:{DEGRADADOS[color]}">{icono}</div>'
            f'<div class="t-cuerpo"><div class="t-titulo">{titulo}</div>'
            f'<div class="t-valor">{valor}<span>{unidad}</span></div><div class="t-detalle">{detalle}</div></div></div>')


def tarjetas(lista: list) -> None:
    """Dibuja una fila de tarjetas KPI."""
    st.markdown(f'<div class="tarjetas">{"".join(lista)}</div>', unsafe_allow_html=True)


def encabezado(titulo: str, subtitulo: str = "", accion=None) -> None:
    """Cabecera centrada (estilo Magnific): título grande y, opcional, subtítulo, con círculos de los colores del
    semáforo a los lados. Si hay un botón de acción, va centrado debajo."""
    st.markdown(f'<div class="cabecera"><h1>{titulo}</h1>' + (f'<p>{subtitulo}</p>' if subtitulo else "") + '</div>',
                unsafe_allow_html=True)
    if accion is not None:
        _, centro, _ = st.columns([2, 1, 2])
        with centro:
            accion()


_PANELES = {"cantidad": 0}     # se reinicia en cada recarga, porque Streamlit vuelve a ejecutar el archivo


def panel(altura: int | None = None):
    """Recuadro blanco (estilo Argon) para gráficos y tablas. Cada panel lleva una clave panel_1, panel_2…
    porque Streamlit no les pone un nombre fijo que el CSS pueda reconocer (ver estilos.css).
    altura (px) iguala los paneles de una misma fila para que queden alineados."""
    _PANELES["cantidad"] += 1
    return st.container(border=True, key=f"panel_{_PANELES['cantidad']}", height=altura or "content")


def titulo_panel(titulo: str, sub: str = "") -> None:
    """Título y subtítulo de un recuadro."""
    st.markdown(f'<div class="panel-titulo">{titulo}</div>' + (f'<div class="panel-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def celda_barra(valor: float, color: str, texto: str | None = None) -> str:
    """Celda de tabla (<table class="reporte">): un número y una mini barra de progreso de su color."""
    texto = texto if texto is not None else pct(valor, 0)
    return (f'<td><b>{texto}</b><div class="mini"><div style="width:{max(0, min(100, valor * 100)):.0f}%;'
            f'background:{color}"></div></div></td>')


def grafico(fig, alto=320) -> None:
    """Dibuja un gráfico de Plotly con el estilo del sistema (letra, colores, márgenes)."""
    fig.update_layout(height=alto, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, sans-serif", color=COLORES["suave"], size=12),
                      legend=dict(orientation="h", y=-0.18, title=None))
    fig.update_xaxes(gridcolor="#e9ecef", griddash="dot", zeroline=False)
    fig.update_yaxes(gridcolor="#e9ecef", griddash="dot", zeroline=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def semaforo(valor: float, clave: str) -> str:
    """Color según la política: 🟢 meta alcanzada · 🟡 sobre el mínimo · 🔴 bajo el mínimo."""
    regla = analisis.POLITICA[clave]
    return "🟢" if valor >= regla["meta"] else "🟡" if valor >= regla["minimo"] else "🔴"


def falta(texto: str, pagina: str) -> None:
    """Aviso de que falta un paso previo."""
    st.info(f"{texto} Ve a **{pagina}** en el menú.", icon=":material/info:")


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 5 · LECTURA DE RESULTADOS
# La app no calcula nada: lee lo que dejaron main.py (data/clean/) y analisis.py (data/resultados/).
# Lo guarda en memoria para ir rápido y lo vuelve a leer solo cuando el archivo cambia.
# ══════════════════════════════════════════════════════════════════════════════════════════════════


def _mtime(ruta: Path) -> float:
    """Fecha de modificación del archivo (0 si no existe): sirve para saber si cambió."""
    return ruta.stat().st_mtime if ruta.exists() else 0


@st.cache_data
def _leer_excel(ruta: str, mtime_archivo: float, hoja=0):
    """Lee un Excel y lo guarda en memoria; se vuelve a leer solo si cambia su fecha."""
    return pd.read_excel(ruta, sheet_name=hoja)


def leer(ruta: Path, hoja=0):
    """Lee una hoja de un Excel de resultados (None si todavía no existe)."""
    return _leer_excel(str(ruta), _mtime(ruta), hoja) if ruta.exists() else None


@st.cache_resource
def _modelo(mtime_archivo: float):
    """Carga el modelo entrenado y lo guarda en memoria hasta que cambie el archivo."""
    return joblib.load(analisis.ARCHIVO_MODELO)


def modelo():
    """El modelo entrenado por analisis.py (None si todavía no existe)."""
    return _modelo(_mtime(analisis.ARCHIVO_MODELO)) if analisis.ARCHIVO_MODELO.exists() else None


@st.cache_data
def _detalle(mtime_pred: float, mtime_clean: float) -> pd.DataFrame:
    """Predicciones + datos legibles del alumno, para tablas y gráficos."""
    pred = pd.read_excel(PRED)
    hojas = pd.read_excel(main.ARCHIVO_CLEAN, sheet_name=["estudiantes", "dataset_modelo"])
    estudiantes_ = hojas["estudiantes"][["id_anonimo", "turno", "pagos_al_dia", "deudor"]]
    modelo_ = hojas["dataset_modelo"][["id_anonimo", "inscritas_1s", "aprobadas_1s", "tasa_aprobacion_1s"]]
    return pred.merge(estudiantes_, on="id_anonimo").merge(modelo_, on="id_anonimo")


def detalle() -> pd.DataFrame | None:
    """Predicciones + datos del alumno, listos para tablas y gráficos."""
    if not (PRED.exists() and main.ARCHIVO_CLEAN.exists()):
        return None
    return _detalle(_mtime(PRED), _mtime(main.ARCHIVO_CLEAN))


def _a_excel(tabla: pd.DataFrame) -> bytes:
    """Convierte una tabla en un archivo Excel para descargar."""
    from io import BytesIO
    salida = BytesIO()
    tabla.to_excel(salida, index=False)
    return salida.getvalue()


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 6 · PROCESAR ARCHIVOS: aquí la app llama a main.py y analisis.py
# Flujo del video: subir archivo → archivos recibidos → procesar (lista de etapas ✅) → ¡Proceso completado!
# ══════════════════════════════════════════════════════════════════════════════════════════════════


# Candado compartido entre sesiones (el link es público): evita que dos personas procesando a la vez
# escriban el mismo archivo al mismo tiempo y lo corrompan.
_CANDADO_PROCESO = threading.Lock()


def _limpiar_resultados() -> None:
    """Un dataset nuevo invalida todo lo calculado con el anterior."""
    for ruta in [main.ARCHIVO_CLEAN, PRED, METRICAS, AUDITORIA, analisis.ARCHIVO_RESUMEN,
                 analisis.ARCHIVO_MODELO, *analisis.GRAFICOS.glob("*.png")]:
        ruta.unlink(missing_ok=True)
    for clave in ("etl_pasos", "etl_resumen", "analisis_pasos"):
        st.session_state.pop(clave, None)
    st.cache_data.clear()
    st.cache_resource.clear()


def _guardar_raw(nombre: str, contenido: bytes) -> None:
    """Solo se procesa un CSV: el anterior se reemplaza."""
    for viejo in main.RAW.glob("*.csv"):
        viejo.unlink()
    (main.RAW / Path(nombre).name).write_bytes(contenido)
    _limpiar_resultados()


def _lista(pasos: list[str], terminado: bool) -> str:
    """HTML de la lista de etapas con ✅ (terminadas) y ⏳ (en curso)."""
    filas = [f'<div class="item-lista">{"✅" if terminado or i < len(pasos) - 1 else "⏳"} {texto}</div>'
             for i, texto in enumerate(pasos)]
    return '<div class="lista-proceso">' + "".join(filas) + "</div>"


def _ejecutar_con_lista(funcion, clave: str, **kwargs) -> dict:
    """Corre main/analisis mostrando cada etapa con ✅ y una barra de avance, como en el video."""
    lista, barra = st.empty(), st.progress(0)
    pasos = []

    def avisar(texto, porcentaje):
        if texto.startswith("¡"):
            return
        pasos.append(texto)
        lista.markdown(_lista(pasos, False), unsafe_allow_html=True)
        barra.progress(porcentaje, text=f"{porcentaje} %")

    resultado = funcion(avisar, **kwargs)
    # El mensaje final ("¡Limpieza completada!"/"¡Análisis completado!") no entra a la lista; sin esto el
    # último paso se quedaba en ⏳ y la barra en 95-96 %, aunque el proceso sí había terminado.
    lista.markdown(_lista(pasos, True), unsafe_allow_html=True)
    barra.progress(100, text="100 %")
    st.session_state[clave] = pasos
    return resultado


@st.dialog("Procesar archivos", width="large")
def ventana_procesar() -> None:
    """Ventana "Procesar archivos": subir el CSV y ejecutar main.py + analisis.py."""
    st.caption("Sube el CSV del dataset (37 columnas). El sistema lo limpia, entrena los modelos y calcula el riesgo "
               "de cada alumno. Tarda 1 a 2 minutos.")
    subido = st.file_uploader("Arrastra tu archivo aquí o haz clic para seleccionar", type=["csv"])
    if subido and st.session_state.get("ultimo_archivo") != subido.file_id:
        _guardar_raw(subido.name, subido.getvalue())
        st.session_state["ultimo_archivo"] = subido.file_id
        registrar(st.session_state["usuario"]["usuario"], "Carga de archivo", subido.name)
    archivos = sorted(main.RAW.glob("*.*"))
    st.markdown(f"**Archivos recibidos ({len(archivos)})**")
    st.markdown("".join(f'<div class="archivo"><span>{"📄" if a.suffix == ".csv" else "📗"} {a.name}</span>'
                        f'<small>{a.stat().st_size / 1024:,.0f} KB ✅</small></div>'.replace(",", " ")
                        for a in archivos), unsafe_allow_html=True)
    hay_csv = any(main.RAW.glob("*.csv"))
    if st.button("Procesar y analizar", icon=":material/play_arrow:", type="primary", width="stretch", disabled=not hay_csv):
        if not _CANDADO_PROCESO.acquire(blocking=False):
            st.warning("Alguien más está procesando archivos en este momento. Espera un minuto y vuelve a intentar.",
                       icon=":material/hourglass_top:")
            return
        try:
            resumen = _ejecutar_con_lista(main.ejecutar, "etl_pasos")
            st.session_state["etl_resumen"] = resumen
            res = _ejecutar_con_lista(analisis.ejecutar, "analisis_pasos")
        except (ValueError, FileNotFoundError) as error:
            st.error(str(error))
            return
        finally:
            _CANDADO_PROCESO.release()
        registrar(st.session_state["usuario"]["usuario"], "Proceso completo",
                       f"{resumen['filas_validas']} alumnos · {res['modelo']}")
        st.cache_data.clear()
        st.cache_resource.clear()
        st.markdown(f'<div class="exito"><span style="font-size:1.6rem">✅</span><div><b>¡Proceso completado!</b><br>'
                    f'{num(resumen["filas_validas"])} alumnos limpiados y analizados · modelo {res["modelo"]}</div></div>',
                    unsafe_allow_html=True)
        if st.button("Ver resultados", type="primary", width="stretch"):
            st.rerun()
    elif not hay_csv:
        st.caption("Primero sube el archivo.")


def boton_procesar() -> None:
    """Botón morado "Procesar archivos" que abre la ventana anterior."""
    if st.button("Procesar archivos", icon=":material/cloud_upload:", type="primary", width="stretch"):
        ventana_procesar()
    st.markdown('<div class="accion-nota">Carga el CSV del dataset para actualizar el análisis.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 7 · PANTALLAS
# ══════════════════════════════════════════════════════════════════════════════════════════════════


# ── 7.1 Inicio ─────────────────────────────────────────────────────────────────────────────────────


# Colores de las tarjetas con ola (degradado de la ola y color de la cifra).
OLAS = {"azul": ("#7dd3fc", "#4f46e5"), "naranja": ("#fde68a", "#f59e0b"), "rojo": ("#fdba74", "#ea580c")}
FORMAS_OLA = ["M0,38 C60,18 110,52 170,32 C220,16 260,34 300,22 L300,60 L0,60 Z",
              "M0,30 C50,44 100,20 160,36 C210,50 250,26 300,34 L300,60 L0,60 Z",
              "M0,44 C70,30 120,40 180,26 C230,14 270,30 300,20 L300,60 L0,60 Z"]


def kpi_ola(titulo: str, valor: str, detalle: str, color: str, forma: int = 0) -> str:
    """Tarjeta KPI centrada con la cifra grande en color y una ola decorativa abajo."""
    claro, oscuro = OLAS[color]
    return (f'<div class="kpi-ola"><div class="kpi-titulo">{titulo}</div>'
            f'<div class="kpi-valor" style="color:{oscuro}">{valor}</div><div class="kpi-detalle">{detalle}</div>'
            f'<svg viewBox="0 0 300 60" preserveAspectRatio="none"><defs><linearGradient id="ola-{color}" x1="0" x2="1">'
            f'<stop offset="0" stop-color="{claro}"/><stop offset="1" stop-color="{oscuro}"/></linearGradient></defs>'
            f'<path d="{FORMAS_OLA[forma % len(FORMAS_OLA)]}" fill="url(#ola-{color})"/></svg></div>')


def barras_composicion(datos: pd.DataFrame) -> str:
    """Barras de progreso: qué % de los alumnos está en cada clase (dato real) y en riesgo alto (modelo)."""
    total = len(datos)
    filas = [(main.GRADUACION, (datos["clase_real"] == main.GRADUACION).sum(), COLORES["graduacion"]),
             (main.ABANDONO, (datos["clase_real"] == main.ABANDONO).sum(), COLORES["abandono"]),
             (main.CONTINUA, (datos["clase_real"] == main.CONTINUA).sum(), COLORES["continua"]),
             ("Riesgo alto (modelo)", (datos["nivel_riesgo"] == "Alto").sum(), "#c2410c")]
    return "".join(
        f'<div class="barra"><div class="barra-cab"><span>{nombre}</span><b>{pct(n / total)}</b></div>'
        f'<div class="barra-fondo"><div style="width:{n / total * 100:.1f}%;background:{color}"></div></div>'
        f'<small>{num(n)} alumnos</small></div>'
        for nombre, n, color in filas)


def lista_alertas(datos: pd.DataFrame, cuantas: int = 7) -> str:
    """Los alumnos con más probabilidad de abandono y qué hacer con cada uno."""
    criticos = datos[datos["nivel_riesgo"] == "Alto"].sort_values("prob_abandono", ascending=False).head(cuantas)
    return "".join(
        f'<div class="alerta"><div class="alerta-cab"><b>{f["id_anonimo"]}</b><span>{pct(f["prob_abandono"], 0)}</span></div>'
        f'<div class="alerta-carrera">{f["carrera"]}</div><div class="alerta-texto">{f["recomendacion"]}</div></div>'
        for _, f in criticos.iterrows())


def inicio() -> None:
    """Pantalla Inicio (dashboard, la visión general): gráfico principal y composición · 3 tarjetas, cómo se
    entrenó el modelo (80/20) y las carreras con más abandono · alertas prioritarias a la derecha.
    El listado completo y filtrable de alumnos vive solo en Estudiantes, para no repetir la misma tabla dos
    veces. Los paneles de cada fila tienen la misma altura para que queden alineados."""
    encabezado("Analiza la deserción de tus estudiantes")
    datos = detalle()
    if datos is None:
        with panel():
            st.markdown('<div class="vacio"><div class="vacio-icono">📂</div><b>Aún no hay datos analizados</b>'
                        + ("Ve a <b style='display:inline;font-size:inherit'>Datos</b> y pulsa "
                           "<b style='display:inline;font-size:inherit'>Procesar archivos</b>."
                           if puede_procesar() else "Pide a un analista que procese el dataset.") + "</div>",
                        unsafe_allow_html=True)
        return

    total = len(datos)
    abandono = int((datos["clase_real"] == main.ABANDONO).sum())
    alto = int((datos["nivel_riesgo"] == "Alto").sum())
    revisar = int((datos["clase_final"] == analisis.REVISAR).sum())

    # ── Fila 1: gráfico principal + composición de los estudiantes ──
    izq, der = st.columns([2.3, 1], gap="medium")
    with izq, panel(altura=370):
        titulo_panel("Abandono según aprobación del 1er sem.", "A más cursos aprobados, menos abandono")
        con_cursos = datos[datos["inscritas_1s"] > 0].copy()
        rangos = ["0 %", "1–25 %", "26–50 %", "51–75 %", "76–99 %", "100 %"]
        con_cursos["rango"] = pd.cut(con_cursos["tasa_aprobacion_1s"], [-0.01, 0, 0.25, 0.5, 0.75, 0.999, 1], labels=rangos)
        tabla = con_cursos.groupby("rango", observed=True).agg(
            real=("clase_real", lambda s: (s == main.ABANDONO).mean()),
            modelo=("prob_abandono", "mean"), alumnos=("id_anonimo", "size")).reset_index()
        fig = go.Figure()
        fig.add_scatter(x=tabla["rango"], y=tabla["real"], name="Abandono real", mode="lines+markers",
                        line=dict(color=COLORES["marca"], width=3, shape="spline"),
                        marker=dict(size=9, color=COLORES["acento"], line=dict(width=2, color="#fff")),
                        customdata=tabla[["alumnos"]],
                        hovertemplate="%{x}<br>Abandono real: %{y:.1%}<br>%{customdata[0]} alumnos<extra></extra>")
        fig.add_scatter(x=tabla["rango"], y=tabla["modelo"], name="Prob. promedio del modelo", mode="lines",
                        line=dict(color="#a5b4fc", width=2, dash="dot", shape="spline"),
                        hovertemplate="%{x}<br>Prob. del modelo: %{y:.1%}<extra></extra>")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Cursos aprobados en el 1er semestre", yaxis_title=None)
        fig.update_xaxes(type="category")      # sin esto Plotly lee "0 %" y "100 %" como números y pierde los demás rangos
        grafico(fig, 275)
    with der, panel(altura=370):
        titulo_panel("Composición de los estudiantes", f"{num(total)} alumnos analizados")
        st.markdown(barras_composicion(datos), unsafe_allow_html=True)

    # ── Fila 2 y 3: tarjetas, indicador circular y barras (izquierda) + alertas (derecha) ──
    izq, der = st.columns([2.3, 1], gap="medium")
    with izq:
        k1, k2, k3 = st.columns(3, gap="medium")
        for col, (titulo, valor, texto, color) in zip((k1, k2, k3), [
                ("Estudiantes", num(total), f"{num(revisar)} por revisar (sin cursos)", "azul"),
                ("Tasa de abandono", pct(abandono / total), f"{num(abandono)} alumnos (dato real)", "naranja"),
                ("Riesgo alto", num(alto), f"{pct(alto / total)} del total (modelo)", "rojo")]):
            with col, panel(altura=190):
                st.markdown(kpi_ola(titulo, valor, texto, color, forma=list(OLAS).index(color)), unsafe_allow_html=True)

        g1, g2 = st.columns([1, 1.9], gap="medium")
        with g1, panel(altura=330):
            titulo_panel("Cómo se entrenó el modelo", "De tus alumnos")
            division = json.loads(analisis.ARCHIVO_RESUMEN.read_text()) if analisis.ARCHIVO_RESUMEN.exists() else None
            if division:
                ent, pru, tot = division["alumnos_entrenamiento"], division["alumnos_prueba"], division["alumnos_total"]
                fig = go.Figure(go.Pie(values=[ent, pru], hole=0.72, sort=False, direction="clockwise",
                                       marker=dict(colors=[COLORES["marca"], COLORES["acento"]], line=dict(color="#fff", width=3)),
                                       textinfo="none", hoverinfo="skip"))
                fig.add_annotation(text=f"<b style='font-size:22px'>{num(tot)}</b><br><span style='font-size:11px'>alumnos</span>",
                                   showarrow=False, font=dict(color=COLORES["texto"]))
                fig.update_layout(showlegend=False)
                grafico(fig, 150)
                st.markdown('<div class="centrado">'
                            f'<span class="punto" style="background:{COLORES["marca"]}"></span>'
                            f'Entrenamiento {pct(ent / tot, 0)} · {num(ent)}<br>'
                            f'<span class="punto" style="background:{COLORES["acento"]}"></span>'
                            f'Evaluación {pct(pru / tot, 0)} · {num(pru)}</div>', unsafe_allow_html=True)
                st.caption("El 20 % evalúa al modelo con alumnos que nunca vio al entrenar.")
        with g2, panel(altura=330):
            titulo_panel("Carreras con más abandono", "Top 6 · dato real")
            top = datos.groupby("carrera")["clase_real"].apply(lambda s: (s == main.ABANDONO).mean()) \
                .sort_values(ascending=False).head(6).iloc[::-1].reset_index(name="valor")
            fig = go.Figure(go.Bar(x=top["valor"], y=top["carrera"], orientation="h",
                                   marker=dict(color=["#fed7aa", "#fdba74", "#fb923c", "#f97316", "#ea580c", "#c2410c"],
                                               cornerradius=6),
                                   text=top["valor"].map(lambda v: pct(v, 0)), textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}<br>Abandono: %{x:.1%}<extra></extra>"))
            fig.update_layout(xaxis=dict(tickformat=".0%", range=[0, top["valor"].max() * 1.2]), yaxis_title=None,
                              bargap=0.35)
            grafico(fig, 250)
    with der, panel(altura=536):
        titulo_panel("Alertas prioritarias", "Alumnos con mayor probabilidad de abandono")
        st.markdown(lista_alertas(datos), unsafe_allow_html=True)


# ── 7.2 Estudiantes ────────────────────────────────────────────────────────────────────────────────


def estudiantes() -> None:
    """Pantalla Estudiantes: lista completa con filtros y exportación a Excel."""
    pred = leer(PRED)
    encabezado("Estudiantes")
    if pred is None:
        falta("Todavía no hay datos analizados.", "Inicio → Procesar archivos")
        return
    with panel():
        c1, c2, c3, c4 = st.columns([1, 1, 1.4, 1.4])
        buscar = c1.text_input("Buscar ID", placeholder="EST-00045")
        nivel = c2.multiselect("Nivel de riesgo", ["Alto", "Medio", "Bajo"])
        clase = c3.multiselect("Clasificación final", main.CLASES + [analisis.REVISAR])
        carrera = c4.multiselect("Carrera", sorted(pred["carrera"].unique()))
        vista = pred
        if buscar:
            vista = vista[vista["id_anonimo"].str.contains(buscar.strip(), case=False)]
        if nivel:
            vista = vista[vista["nivel_riesgo"].isin(nivel)]
        if clase:
            vista = vista[vista["clase_final"].isin(clase)]
        if carrera:
            vista = vista[vista["carrera"].isin(carrera)]
        vista = vista.sort_values("prob_abandono", ascending=False)
        st.caption(f"{num(len(vista))} de {num(len(pred))} alumnos")
        # Solo lo que necesita un usuario; "clase_modelo" y "reglas" (más técnicas) van igual en el Excel exportado.
        st.dataframe(vista[["id_anonimo", "carrera", "prob_abandono", "nivel_riesgo", "clase_final",
                            "recomendacion", "clase_real"]], hide_index=True, height=520, width="stretch",
                     column_config={"id_anonimo": "ID", "carrera": "Carrera",
                                    "prob_abandono": st.column_config.ProgressColumn("Prob. abandono", format="percent", min_value=0, max_value=1),
                                    "nivel_riesgo": "Riesgo", "clase_final": "Clasificación",
                                    "recomendacion": "Recomendación", "clase_real": "Real"})
        if st.download_button("Descargar selección (Excel)", _a_excel(vista), "estudiantes_riesgo.xlsx",
                              icon=":material/download:"):
            registrar(st.session_state["usuario"]["usuario"], "Exportación", f"{len(vista)} alumnos")


# ── 7.3 Carreras ───────────────────────────────────────────────────────────────────────────────────


def carreras() -> None:
    """Pantalla Carreras: dónde priorizar la intervención, no solo una tabla de números.
    El gráfico de burbujas es la pieza principal (tamaño de la carrera vs. abandono, la burbuja crece con el
    riesgo alto); la tabla con el detalle exacto de las 17 carreras queda en un desplegable, como apoyo."""
    encabezado("Carreras")
    datos = detalle()
    if datos is None:
        falta("Todavía no hay datos analizados.", "Inicio → Procesar archivos")
        return
    resumen = datos.groupby("carrera").agg(
        alumnos=("id_anonimo", "size"),
        abandono=("clase_real", lambda s: (s == main.ABANDONO).mean()),
        continua=("clase_real", lambda s: (s == main.CONTINUA).mean()),
        graduacion=("clase_real", lambda s: (s == main.GRADUACION).mean()),
        riesgo_alto=("nivel_riesgo", lambda s: int((s == "Alto").sum())),
        prob=("prob_abandono", "mean")).sort_values("abandono", ascending=False).reset_index()

    # Bajo/medio/alto abandono por tercios (terciles), el mismo semáforo que en el resto del sistema.
    resumen["zona"] = pd.qcut(resumen["abandono"].rank(method="first"), 3,
                              labels=["Bajo abandono", "Abandono medio", "Abandono alto"])
    # La carrera que más conviene atender primero: muchos alumnos Y abandono alto a la vez.
    resumen["prioridad"] = resumen["alumnos"].rank() * resumen["abandono"].rank()
    top = resumen.sort_values("prioridad", ascending=False).iloc[0]

    with panel():
        titulo_panel("¿Dónde priorizar?", "Cada burbuja es una carrera · tamaño = alumnos en riesgo alto")
        mediana_x, mediana_y = resumen["alumnos"].median(), resumen["abandono"].median()
        margen_x, margen_y = resumen["alumnos"].max() * 1.12, resumen["abandono"].max() * 1.12
        fig = px.scatter(resumen, x="alumnos", y="abandono", size="riesgo_alto", color="zona", size_max=50,
                         color_discrete_map={"Abandono alto": COLORES["abandono"], "Abandono medio": COLORES["continua"],
                                             "Bajo abandono": COLORES["graduacion"]},
                         category_orders={"zona": ["Abandono alto", "Abandono medio", "Bajo abandono"]},
                         custom_data=["carrera", "riesgo_alto"])
        # Zona sombreada de prioridad alta (muchos alumnos + mucho abandono), antes de las burbujas.
        fig.add_shape(type="rect", x0=mediana_x, x1=margen_x, y0=mediana_y, y1=margen_y,
                      fillcolor=COLORES["abandono"], opacity=0.06, line_width=0, layer="below")
        fig.add_annotation(x=margen_x, y=margen_y, text="Prioridad alta", showarrow=False, xanchor="right",
                           yanchor="top", font=dict(size=10, color=COLORES["abandono"]), bgcolor="#fff",
                           borderpad=3)
        fig.update_traces(marker=dict(opacity=0.82, line=dict(width=2, color="#fff")), selector=dict(mode="markers"),
                          hovertemplate="<b>%{customdata[0]}</b><br>Alumnos: %{x}<br>Abandono: %{y:.0%}<br>"
                                        "Riesgo alto: %{customdata[1]} alumnos<extra></extra>")
        fig.add_vline(x=mediana_x, line_dash="dot", line_width=1, line_color="#d4d4d8")
        fig.add_hline(y=mediana_y, line_dash="dot", line_width=1, line_color="#d4d4d8")
        fig.add_annotation(x=top["alumnos"], y=top["abandono"], text=f"<b>{top['carrera']}</b>", showarrow=True,
                           arrowhead=0, arrowwidth=1.5, arrowcolor=COLORES["suave"], ax=0, ay=-34,
                           font=dict(size=11, color=COLORES["texto"]), bgcolor="#fff", bordercolor="#e4e4e7",
                           borderwidth=1, borderpad=4)
        fig.update_layout(xaxis_title="Alumnos en la carrera", yaxis_title="Abandono (dato real)",
                          yaxis_tickformat=".0%", yaxis_range=[0, margen_y], xaxis_range=[0, margen_x])
        grafico(fig, 420)
        st.caption(f"**{top['carrera']}** combina muchos alumnos y abandono alto: es donde más impacto "
                   "tendría intervenir primero.")

    with st.expander("Ver el detalle completo de las 17 carreras"):
        leyenda = "".join(f'<span class="punto" style="background:{COLOR_CLASE[c]}"></span>{c}&nbsp;&nbsp;&nbsp;'
                          for c in main.CLASES)
        titulo_panel("Comparación de carreras", leyenda)
        filas = "".join(
            f'<tr><td class="celda-id">{f.carrera}</td><td class="num">{num(f.alumnos)}</td>'
            f'<td><div class="stack" title="{main.ABANDONO}: {pct(f.abandono)} · {main.CONTINUA}: {pct(f.continua)} · '
            f'{main.GRADUACION}: {pct(f.graduacion)}">'
            f'<span style="width:{f.abandono * 100:.1f}%;background:{COLORES["abandono"]}"></span>'
            f'<span style="width:{f.continua * 100:.1f}%;background:{COLORES["continua"]}"></span>'
            f'<span style="width:{f.graduacion * 100:.1f}%;background:{COLORES["graduacion"]}"></span></div></td>'
            f'<td class="num">{num(f.riesgo_alto)}</td>' + celda_barra(f.prob, COLORES["abandono"]) + '</tr>'
            for f in resumen.sort_values("abandono", ascending=False).itertuples())
        st.markdown('<table class="reporte"><thead><tr><th>Carrera</th><th class="num">Alumnos</th>'
                    '<th>Composición (Abandono · Matrícula · Graduación)</th><th class="num">Riesgo alto</th>'
                    f'<th>Prob. media abandono</th></tr></thead><tbody>{filas}</tbody></table>', unsafe_allow_html=True)


# ── 7.4 Evaluar alumno ─────────────────────────────────────────────────────────────────────────────


def evaluar() -> None:
    """Pantalla Evaluar alumno: simulador amigable. Cambia los datos de un alumno con controles sencillos
    (deslizadores e interruptores) y el resultado se ve como un medidor, no como tarjetas de números sueltos."""
    encabezado("Evaluar alumno")
    info = modelo()
    if info is None or not main.ARCHIVO_CLEAN.exists():
        falta("Todavía no hay un modelo entrenado.", "Inicio → Procesar archivos")
        return
    if not info["activo"]:
        st.warning("El modelo actual no cumple la política de rendimiento: el resultado es solo referencial.",
                   icon=":material/warning:")
    datos = leer(main.ARCHIVO_CLEAN, "dataset_modelo")
    estudiantes_ = leer(main.ARCHIVO_CLEAN, "estudiantes")

    izq, der = st.columns([1, 1.15], gap="medium")
    with izq, panel():
        id_alumno = st.selectbox("Alumno", datos["id_anonimo"], index=44)
        fila = datos[datos["id_anonimo"] == id_alumno].iloc[0].copy()
        perfil = estudiantes_[estudiantes_["id_anonimo"] == id_alumno].iloc[0]
        iniciales = id_alumno.split("-")[-1][-2:]
        st.markdown(f'<div class="fila-lista" style="padding:.5rem 0 1rem"><div class="avatar">{iniciales}</div>'
                    f'<div class="fila-cuerpo"><div class="fila-titulo">{perfil["carrera"]}</div>'
                    f'<div class="fila-sub">{perfil["turno"]} · {perfil["edad_ingreso"]:.0f} años · '
                    f'resultado real: <b>{perfil["clase_real"]}</b></div></div></div>', unsafe_allow_html=True)

        titulo_panel("📚 1er semestre")
        fila["inscritas_1s"] = st.slider("Cursos inscritos", 0, 26, int(fila["inscritas_1s"]))
        if fila["inscritas_1s"] == 0:
            # st.slider no acepta mínimo = máximo (ni deshabilitado); con 0 cursos no hay nada que aprobar.
            fila["aprobadas_1s"] = 0
            st.number_input("Cursos aprobados", 0, 0, 0, disabled=True,
                            help="Sin cursos inscritos no hay cursos que aprobar.")
        else:
            fila["aprobadas_1s"] = st.slider("Cursos aprobados", 0, int(fila["inscritas_1s"]),
                                             min(int(fila["aprobadas_1s"]), int(fila["inscritas_1s"])))
        tasa = fila["aprobadas_1s"] / fila["inscritas_1s"] if fila["inscritas_1s"] else 0
        st.markdown(f'<div class="centrado" style="margin:-.6rem 0 .8rem">'
                    f'Aprueba el <b style="color:{COLORES["marca"]}">{pct(tasa, 0)}</b> de sus cursos</div>',
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        fila["evaluaciones_1s"] = a.number_input("Evaluaciones rendidas", 0, 45, int(fila["evaluaciones_1s"]))
        fila["nota_1s"] = b.number_input("Nota promedio (0-20)", 0.0, 20.0, float(fila["nota_1s"]), 0.5)

        titulo_panel("💳 Situación económica")
        a, b, c = st.columns(3)
        fila["pagos_al_dia"] = int(a.toggle("Pagos al día", bool(fila["pagos_al_dia"])))
        fila["deudor"] = int(b.toggle("Deudor", bool(fila["deudor"])))
        fila["becado"] = int(c.toggle("Becado", bool(fila["becado"])))

    entrada = main.agregar_derivadas(pd.DataFrame([fila]))[info["variables"]]
    prob = info["pipeline"].predict_proba(entrada)[0]
    clase_modelo = main.CLASES[int(analisis.predecir(prob.reshape(1, -1), info["umbral_abandono"])[0])]
    resultado = analisis.aplicar_reglas(prob[0], clase_modelo, fila.to_dict())
    color_nivel = {"Alto": COLORES["abandono"], "Medio": COLORES["continua"], "Bajo": COLORES["graduacion"]}

    with der:
        with panel(altura=300):
            titulo_panel("Riesgo de abandono")
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=prob[0] * 100, number={"suffix": " %", "font": {"size": 36}},
                gauge={"axis": {"range": [0, 100], "ticksuffix": " %", "tickfont": {"size": 10}},
                       "bar": {"color": color_nivel[resultado["nivel_riesgo"]], "thickness": 0.3},
                       "bgcolor": "#fff", "borderwidth": 0,
                       "steps": [{"range": [0, 30], "color": "#e0f2fe"}, {"range": [30, 60], "color": "#fef3c7"},
                                {"range": [60, 100], "color": "#fee2e2"}],
                       "threshold": {"line": {"color": COLORES["texto"], "width": 2}, "thickness": 0.85,
                                    "value": info["umbral_abandono"] * 100}}))
            fig.update_layout(height=160, margin=dict(l=20, r=20, t=10, b=0),
                              font=dict(family="Inter, sans-serif", color=COLORES["suave"]))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            st.markdown(f'<div class="centrado">'
                        f'<span class="etq {ETIQUETA_RIESGO[resultado["nivel_riesgo"]]}">Riesgo {resultado["nivel_riesgo"]}</span>'
                        f'&nbsp; Estado: {resultado["estado_1s"]}</div>', unsafe_allow_html=True)
        with panel():
            titulo_panel("Clasificación", f"Modelo: {clase_modelo} → final con reglas: {resultado['clase_final']}")
            tabla = pd.DataFrame({"clase": main.CLASES, "probabilidad": prob})
            fig = px.bar(tabla, x="probabilidad", y="clase", orientation="h", color="clase",
                         color_discrete_map=COLOR_CLASE, text=tabla["probabilidad"].map(lambda v: pct(v)))
            fig.update_traces(marker_cornerradius=6, hovertemplate="%{y}: %{x:.1%}<extra></extra>")
            fig.update_layout(showlegend=False, xaxis_tickformat=".0%", xaxis_range=[0, 1], xaxis_title=None, yaxis_title=None)
            grafico(fig, 170)
        with panel():
            titulo_panel("¿Por qué?", "Reglas de negocio que se activaron")
            codigos = [c.strip() for c in resultado["reglas"].split(",") if c.strip() != "—"]
            if codigos:
                st.markdown("".join(f'<div class="regla"><b>{c}</b>{analisis.REGLAS[c]}</div>' for c in codigos),
                            unsafe_allow_html=True)
            else:
                st.caption("Ninguna regla especial: se mantiene la predicción del modelo.")
            st.markdown(f'<div class="exito" style="background:#eef2ff;color:{COLORES["marca_oscuro"]}">'
                        f'<span style="font-size:1.4rem">👉</span><div><b>Recomendación</b><br>'
                        f'{resultado["recomendacion"]}</div></div>', unsafe_allow_html=True)


# ── 7.5 Análisis (pestañas Modelos · Exploratorio · Auditoría ética) ───────────────────────────────


def analisis_pagina() -> None:
    """Pantalla Análisis: pestañas Modelos, Exploratorio y Auditoría ética."""
    encabezado("Análisis")
    pestanas = st.tabs(["Modelos", "Exploratorio", "Auditoría ética"])
    with pestanas[0]:
        modelos()
    with pestanas[1]:
        exploratorio()
    with pestanas[2]:
        etica()


RECOMENDACIONES = {
    "Random Forest": "Modelo de fábrica, hecho a mano (sin búsqueda automática de hiperparámetros). "
        "Es el único que cumplía los 4 mínimos de la política antes de este experimento. Recomendado si quieres "
        "el sistema más probado y estable.",
    "Random Forest + genético": "El algoritmo genético mejoró el F1 macro y el accuracy general, pero bajó el "
        "recall de Abandono por debajo del mínimo (75 %) — deja escapar más desertores reales a cambio de un "
        "promedio ligeramente mejor. No recomendado si lo más importante es no dejar pasar a nadie en riesgo.",
    "SVM + genético": "Mejor accuracy y precisión que Random Forest, pero el mismo problema: el recall de "
        "Abandono queda por debajo del mínimo. Útil para mostrar que se probó una familia de modelos distinta "
        "(frontera de margen máximo), no para usar en producción tal cual.",
}


def _leer_comparacion_alternativas() -> dict | None:
    """Resultados de SVM+genético y Random Forest+genético (ver experimento_svm_genetico.py). None si
    todavía no se calcularon."""
    if not experimento.ARCHIVO_COMPARACION.exists():
        return None
    return json.loads(experimento.ARCHIVO_COMPARACION.read_text())


def _hacer_backup_original() -> None:
    """La primera vez que se cambia de modelo activo, guarda una copia de cómo estaba todo (Random
    Forest de fábrica), para poder volver con un clic."""
    if BACKUP_METRICAS.exists():
        return
    shutil.copy(METRICAS, BACKUP_METRICAS)
    shutil.copy(analisis.ARCHIVO_MODELO, BACKUP_MODELO)
    shutil.copy(analisis.ARCHIVO_RESUMEN, BACKUP_RESUMEN)


def aplicar_eleccion(nombre: str, datos: dict | None) -> None:
    """Deja 'nombre' como el modelo activo del sistema: reemplaza modelo_temprano.joblib, resumen.json,
    y las hojas de metricas_modelos.xlsx que ya usan las pantallas existentes (comparacion/por_clase/
    confusion/importancia_variables/fuga_temporal) — así TODO el dashboard (gráficos incluidos) se
    actualiza solo, sin tener que reescribir esas pantallas."""
    _hacer_backup_original()

    if nombre == "Random Forest":
        shutil.copy(BACKUP_METRICAS, METRICAS)
        shutil.copy(BACKUP_MODELO, analisis.ARCHIVO_MODELO)
        shutil.copy(BACKUP_RESUMEN, analisis.ARCHIVO_RESUMEN)
        return

    alternativa = joblib.load(Path(datos["archivo"]))
    joblib.dump({"pipeline": alternativa["pipeline"], "umbral_abandono": alternativa["umbral_abandono"],
                "algoritmo": nombre, "variables": alternativa["variables"], "clases": alternativa["clases"],
                "metricas": {k: datos[k] for k in analisis.POLITICA}, "activo": datos["cumple_politica"],
                "fecha": datetime.now().isoformat(timespec="seconds")}, analisis.ARCHIVO_MODELO)

    base_resumen = json.loads(BACKUP_RESUMEN.read_text())
    resumen = {**base_resumen, "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "modelo": nombre,
              "activo": datos["cumple_politica"], "umbral_abandono": datos["umbral_abandono"],
              "metricas": {k: round(float(datos[k]), 4) for k in list(analisis.POLITICA) + ["accuracy"]}}
    analisis.ARCHIVO_RESUMEN.write_text(json.dumps(resumen, ensure_ascii=False, indent=2))

    hojas = pd.read_excel(BACKUP_METRICAS, sheet_name=None)
    comparacion = hojas["comparacion"].copy()
    if nombre not in comparacion["modelo"].values:
        fila = {"modelo": nombre, "papel": "Predictivo", **{k: datos[k] for k in analisis.POLITICA},
               "accuracy": datos["accuracy"], "umbral_abandono": datos["umbral_abandono"],
               "recall_abandono_cv": datos["recall_abandono"], "f1_macro_cv": datos["f1_macro"],
               "cumple_politica": datos["cumple_politica"],
               "mejora_recall_vs_baseline": datos["recall_abandono"] - comparacion.iloc[0]["recall_abandono"],
               "elegido": False}
        comparacion = pd.concat([comparacion, pd.DataFrame([fila])], ignore_index=True)
    comparacion["elegido"] = comparacion["modelo"] == nombre
    hojas["comparacion"] = comparacion
    hojas["por_clase"] = pd.DataFrame(datos["reporte_por_clase"])
    hojas["confusion"] = pd.DataFrame(datos["matriz_confusion"])
    hojas["importancia_variables"] = pd.DataFrame(datos["importancia_variables"])
    hojas["fuga_temporal"] = pd.DataFrame(datos["fuga_temporal"])
    with pd.ExcelWriter(METRICAS) as excel:
        for hoja_nombre, df in hojas.items():
            df.to_excel(excel, sheet_name=hoja_nombre, index=False)


@st.dialog("Elegir modelo", width="large")
def ventana_elegir_modelo(nombre: str, datos: dict | None, activo_hoy: str) -> None:
    """Pantalla flotante: confirma qué modelo se va a usar, muestra sus 6 métricas, matriz de
    confusión, acierto por clase, variables importantes y fuga temporal, más la recomendación — y
    recién con el botón de confirmar se vuelve de verdad el modelo activo del sistema."""
    st.markdown(f"### Vas a usar: **{nombre}**" + (" (ya es el activo)" if nombre == activo_hoy else ""))

    if nombre == "Random Forest":
        fuente_metricas = BACKUP_METRICAS if BACKUP_METRICAS.exists() else METRICAS
        fuente_resumen = BACKUP_RESUMEN if BACKUP_RESUMEN.exists() else analisis.ARCHIVO_RESUMEN
        m = json.loads(fuente_resumen.read_text())["metricas"]
        hojas = pd.read_excel(fuente_metricas, sheet_name=["por_clase", "confusion", "importancia_variables", "fuga_temporal"])
        matriz_df, importancia_df, fuga_df = hojas["confusion"], hojas["importancia_variables"], hojas["fuga_temporal"]
        reporte_df = reporte_clasificacion(hojas["por_clase"], matriz_df)
    else:
        m = datos
        matriz_df = pd.DataFrame(datos["matriz_confusion"])
        importancia_df = pd.DataFrame(datos["importancia_variables"])
        fuga_df = pd.DataFrame(datos["fuga_temporal"])
        reporte_df = reporte_clasificacion(pd.DataFrame(datos["reporte_por_clase"]), matriz_df)

    # Mismas 6 tarjetas, mismo orden y mismas métricas (ponderado 3 categorías) que la pantalla principal,
    # para que las 3 opciones se puedan comparar de verdad entre sí.
    ponderado = reporte_df.set_index("clase").loc["Promedio ponderado"]
    tarjetas([
        tarjeta("Accuracy", pct(m["accuracy"], 0), "", "3 categorías", "objetivo", "celeste"),
        tarjeta("Accuracy sí/no", pct(m["accuracy_2_clases"], 0), "", "2 categorías", "check", "celeste"),
        tarjeta("Recall", pct(ponderado["recall"], 0), "", "3 categorías", "lupa", "indigo"),
        tarjeta("Recall abandono", pct(m["recall_abandono"], 0), "", "Desertores detectados", "usuario_x", "naranja"),
        tarjeta("Precisión", pct(ponderado["precision"], 0), "", "Promedio 3 categorías", "campana", "violeta"),
        tarjeta("F1 score", dec(ponderado["f1"], 2), "", "Promedio 3 categorías", "actividad", "violeta"),
    ])

    cumple = m.get("cumple_politica", m["recall_abandono"] >= analisis.POLITICA["recall_abandono"]["minimo"])
    if cumple:
        st.success("Cumple todos los mínimos de la política.", icon=":material/verified:")
    else:
        st.warning("NO cumple todos los mínimos de la política (se puede usar igual, pero el sistema lo "
                   "marcará como \"no oficial\").", icon=":material/warning:")

    izq, der = st.columns([1.05, 1], gap="medium")
    with izq, panel(altura=560):
        titulo_panel("Matriz de confusión", f"{num(sum(matriz_df[main.CLASES].sum()))} alumnos de prueba")
        matriz_confusion(matriz_df)
    with der:
        with panel(altura=300):
            acierto_por_clase(reporte_df)
        with panel(altura=244):
            fuga_temporal(fuga_df)
    with panel():
        variables_importantes(tabla=importancia_df)

    st.markdown("**Recomendación**")
    st.info(RECOMENDACIONES.get(nombre, ""))

    if st.button("Sí, usar este modelo en el sistema", type="primary", icon=":material/check_circle:",
                disabled=nombre == activo_hoy, width="stretch"):
        aplicar_eleccion(nombre, datos)
        registrar(st.session_state["usuario"]["usuario"], "Cambio manual de modelo", nombre)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.success("Listo, este modelo ya quedó activo.")
        st.rerun()


def comparacion_alternativas(activo_hoy: str) -> None:
    """3 opciones en fila (Random Forest de fábrica, Random Forest+genético, SVM+genético), con sus 6
    métricas; "Ver y elegir" abre la ventana flotante con el detalle completo y el botón para confirmar."""
    titulo_panel("Comparar con SVM y algoritmo genético",
                "Mismos 885 alumnos de prueba y el mismo split que el modelo activo — comparación justa.")
    alternativas = _leer_comparacion_alternativas()

    if alternativas is None:
        st.info("Todavía no se calculó la comparación. Corre `python experimento_svm_genetico.py` desde la "
                "terminal del proyecto (tarda 10-15 minutos, usa algoritmo genético).", icon=":material/science:")
        return

    opciones = {"Random Forest": None, **alternativas}
    columnas = st.columns(len(opciones))
    for columna, (nombre, datos) in zip(columnas, opciones.items()):
        with columna:
            m = datos if datos is not None else json.loads(
                (BACKUP_RESUMEN if BACKUP_RESUMEN.exists() else analisis.ARCHIVO_RESUMEN).read_text())["metricas"]
            es_activo = nombre == activo_hoy
            st.markdown(f"**{nombre}**" + (" ⭐ activo" if es_activo else ""))
            st.markdown(f"Accuracy **{pct(m['accuracy'], 0)}** · Recall abandono **{pct(m['recall_abandono'], 0)}**")
            if st.button("Ver y elegir", key=f"ver_{nombre}", width="stretch"):
                ventana_elegir_modelo(nombre, datos, activo_hoy)


def modelos() -> None:
    """Pestaña Modelos: tarjetas de métricas, comparación, matriz de confusión y más."""
    resumen = leer(METRICAS, "comparacion")
    elegido = resumen[resumen["elegido"]].iloc[0] if resumen is not None else None

    with panel():
        if st.button("Volver a entrenar los modelos", icon=":material/model_training:", type="primary",
                    disabled=not main.ARCHIVO_CLEAN.exists(), help="≈ 1 a 2 minutos"):
            if not _CANDADO_PROCESO.acquire(blocking=False):
                st.warning("Alguien más está procesando archivos en este momento. Espera un minuto y vuelve a intentar.",
                           icon=":material/hourglass_top:")
            else:
                try:
                    barra = st.progress(0, text="Iniciando…")
                    res = analisis.ejecutar(lambda texto, p: barra.progress(p, text=texto))
                finally:
                    _CANDADO_PROCESO.release()
                registrar(st.session_state["usuario"]["usuario"], "Modelo entrenado",
                               f"{res['modelo']} · activo={res['activo']}")
                st.cache_data.clear()
                st.cache_resource.clear()
                st.rerun()
    if elegido is None:
        if not main.ARCHIVO_CLEAN.exists():
            falta("Primero hay que procesar los archivos.", "Inicio → Procesar archivos")
        return

    info = modelo()
    if info and info["activo"]:
        st.success(f"Modelo activo: **{info['algoritmo']}** · umbral de abandono {pct(info['umbral_abandono'], 0)} · "
                   f"entrenado {info['fecha'].replace('T', ' ')}", icon=":material/verified:")
    elif info:
        st.error(f"**{info['algoritmo']}** fue el mejor, pero **no cumple todos los mínimos** de la política: "
                 "no se activa. Las predicciones se muestran solo como referencia.", icon=":material/block:")

    tarjetas_reporte(elegido)

    with st.expander("Detalle técnico: comparación de los 3 modelos (para el informe)"):
        titulo_panel("Comparación de modelos", "Papel: Baseline = punto de comparación · Explicativo = sus reglas se pueden leer · "
                     "Predictivo = el modelo que usa el sistema. Umbral: probabilidad desde la cual se marca Abandono (elegido solo con "
                     "datos de entrenamiento).")
        tabla = resumen.copy()
        for k in analisis.POLITICA:
            tabla[k] = tabla[k].map(lambda v, k=k: f"{semaforo(v, k)} {dec(v)}")
        tabla["umbral_abandono"] = tabla["umbral_abandono"].map(lambda v: pct(v, 0))
        tabla["cumple_politica"] = tabla["cumple_politica"].map({True: "✅ Sí", False: "❌ No"})
        tabla["elegido"] = tabla["elegido"].map({True: "⭐", False: ""})
        tabla["mejora_recall_vs_baseline"] = resumen["mejora_recall_vs_baseline"].map(lambda v: f"{v * 100:+.1f} pts".replace(".", ","))
        tabla["accuracy"] = resumen["accuracy"].map(dec)
        st.dataframe(tabla[["elegido", "modelo", "papel", "recall_abandono", "accuracy_2_clases", "f1_macro",
                            "precision_abandono", "accuracy", "umbral_abandono", "mejora_recall_vs_baseline", "cumple_politica"]],
                     hide_index=True, width="stretch",
                     column_config={"elegido": "", "modelo": "Modelo", "papel": "Papel", "recall_abandono": "Recall abandono",
                                    "accuracy_2_clases": "Accuracy 2 clases",
                                    "accuracy": "Accuracy 3 clases", "f1_macro": "F1 macro", "precision_abandono": "Precisión abandono",
                                    "umbral_abandono": "Umbral", "mejora_recall_vs_baseline": "Recall vs. baseline",
                                    "cumple_politica": "Cumple política"})

    with panel():
        comparacion_alternativas(info["algoritmo"] if info else "Random Forest")

    # Fila 1: matriz de confusión (izquierda) · reporte por clase y fuga temporal apilados (derecha), a la misma altura.
    izq, der = st.columns([1.05, 1], gap="medium")
    with izq, panel(altura=560):
        division = json.loads(analisis.ARCHIVO_RESUMEN.read_text()) if analisis.ARCHIVO_RESUMEN.exists() else {}
        titulo_panel("Matriz de confusión", f"{num(division.get('alumnos_prueba', 0))} alumnos de prueba · índigo = aciertos · celeste = errores")
        matriz_confusion()
    with der:
        with panel(altura=300):
            acierto_por_clase()
        with panel(altura=244):
            fuga_temporal()

    # Fila 2: lo que más influye en la predicción.
    with panel():
        variables_importantes()


CORTO = {main.ABANDONO: "Abandono", main.CONTINUA: "Matrícula", main.GRADUACION: "Graduación"}


def conteos_calidad() -> dict:
    """Cada métrica en alumnos, a partir de la matriz de confusión de los datos de prueba."""
    matriz = leer(METRICAS, "confusion")
    if matriz is None:
        return {}
    m = matriz.set_index("real")
    detectados, reales, marcados = m.at[main.ABANDONO, main.ABANDONO], m.loc[main.ABANDONO].sum(), m[main.ABANDONO].sum()
    total = int(m.values.sum())
    no_abandono = total - reales - marcados + detectados
    return {"recall_abandono": f"{num(detectados)} de {num(reales)} desertores",
            "precision_abandono": f"{num(detectados)} de {num(marcados)} alertas",
            "accuracy_2_clases": f"{num(detectados + no_abandono)} de {num(total)} alumnos",
            "accuracy": f"{num(int(sum(m.at[c, c] for c in main.CLASES)))} de {num(total)} alumnos",
            "f1_macro": "promedio de las 3 clases"}


def reporte_clasificacion(tabla: pd.DataFrame | None = None, matriz: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Como el classification_report de scikit-learn: cada clase + accuracy + promedio macro y ponderado.
    Si no se pasan tabla/matriz (comparando una alternativa), lee las del modelo activo."""
    if tabla is None:
        tabla = leer(METRICAS, "por_clase")
    if matriz is None:
        matriz = leer(METRICAS, "confusion")
    if tabla is None or matriz is None:
        return None
    pesos = tabla["alumnos_reales"] / tabla["alumnos_reales"].sum()
    m = matriz.set_index("real")
    accuracy = sum(m.at[c, c] for c in main.CLASES) / m.values.sum()
    return pd.concat([tabla, pd.DataFrame([
        {"clase": "Accuracy", "alumnos_reales": tabla["alumnos_reales"].sum(), "precision": None, "recall": None, "f1": accuracy},
        {"clase": "Promedio macro", "alumnos_reales": tabla["alumnos_reales"].sum(), **tabla[["precision", "recall", "f1"]].mean().to_dict()},
        {"clase": "Promedio ponderado", "alumnos_reales": tabla["alumnos_reales"].sum(),
         **{k: float((tabla[k] * pesos).sum()) for k in ["precision", "recall", "f1"]}},
    ])], ignore_index=True)


def tarjetas_reporte(elegido: pd.Series) -> None:
    """Tarjetas para el usuario: los totales del reporte (promedio ponderado de las 3 clases) y los dos
    indicadores que más importan para la deserción. Solo lo necesario: título, cifra y una línea."""
    reporte = reporte_clasificacion()
    conteos = conteos_calidad()
    if reporte is None:
        return
    ponderado = reporte.set_index("clase").loc["Promedio ponderado"]
    rango_pdf = "✓ PDF" if 0.75 <= elegido["accuracy_2_clases"] <= 0.95 else "fuera del rango del PDF"
    # En pares: cada métrica general junto a su versión más específica.
    tarjetas([
        tarjeta("Accuracy<small>3 categorías · clase exacta</small>", pct(elegido["accuracy"], 0), "",
                conteos.get("accuracy", ""), "objetivo", "celeste"),
        tarjeta("Accuracy sí/no<small>2 categorías · ¿abandona?</small>", pct(elegido["accuracy_2_clases"], 0), "",
                f'{conteos.get("accuracy_2_clases", "")} · {rango_pdf}', "check", "celeste"),
        tarjeta("Recall<small>3 categorías</small>", pct(ponderado["recall"], 0), "",
                "Alumnos reconocidos", "lupa", "indigo"),
        tarjeta("Recall abandono<small>Desertores detectados</small>", pct(elegido["recall_abandono"], 0), "",
                conteos.get("recall_abandono", ""), "usuario_x", "naranja"),
        tarjeta("Precisión<small>Promedio 3 categorías</small>", pct(ponderado["precision"], 0), "",
                "Alertas correctas", "campana", "violeta"),
        tarjeta("F1 score<small>Promedio 3 categorías</small>", dec(ponderado["f1"], 2), "",
                "Equilibrio precisión-recall", "actividad", "violeta"),
    ])


def matriz_confusion(matriz: pd.DataFrame | None = None) -> None:
    """Matriz de confusión limpia: los aciertos (diagonal) en índigo vivo y los errores en celeste; cuanto más
    % de su fila, más intenso. Cada celda dice cuántos alumnos son y qué % de su clase real.
    Filas = lo que pasó; columnas = lo que predijo el modelo."""
    if matriz is None:
        matriz = leer(METRICAS, "confusion")
    if matriz is None:
        return
    m = matriz.set_index("real")[main.CLASES]
    conteos = m.to_numpy()
    por_fila = conteos / conteos.sum(axis=1, keepdims=True)
    filas = [f"{c}<br><span style='font-size:11px;color:{COLORES['suave']}'>{num(n)} alumnos</span>"
             for c, n in zip(main.CLASES, conteos.sum(axis=1))]
    # Una sola escala con dos tramos: 0–0,5 para errores (celeste) y 0,5–1 para aciertos (índigo vivo).
    acierto = np.eye(len(main.CLASES), dtype=bool)
    color = np.where(acierto, 0.5 + por_fila * 0.5, por_fila * 0.5)
    fig = go.Figure(go.Heatmap(z=color, x=main.CLASES, y=filas, xgap=6, ygap=6, showscale=False, zmin=0, zmax=1,
                               colorscale=[[0, "#f0f9ff"], [0.5, "#7dd3fc"], [0.5, "#a5b4fc"], [1, COLORES["marca"]]],
                               customdata=np.dstack([conteos, por_fila]),
                               hovertemplate="Real: %{y}<br>Predicción: %{x}<br>%{customdata[0]} alumnos "
                                             "(%{customdata[1]:.0%})<extra></extra>"))
    for i, fila in enumerate(filas):
        for j, columna in enumerate(main.CLASES):
            oscuro = i == j and por_fila[i, j] > 0.3            # aciertos: texto blanco sobre índigo
            fig.add_annotation(x=columna, y=fila, showarrow=False,
                               text=f"<b style='font-size:20px'>{num(conteos[i, j])}</b><br>{pct(por_fila[i, j], 0)}",
                               font=dict(color="#fff" if oscuro else COLORES["texto"], size=12))
    fig.update_layout(xaxis=dict(title="Predicción del modelo", showgrid=False),
                      yaxis=dict(title=None, autorange="reversed", showgrid=False))
    grafico(fig, 430)


def acierto_por_clase(reporte: pd.DataFrame | None = None) -> None:
    """Reporte de clasificación (como classification_report) en una tabla propia: cada categoría con su color,
    valores en % con una mini barra, y los promedios en filas grises. La accuracy va como etiqueta en el título."""
    if reporte is None:
        reporte = reporte_clasificacion()
    if reporte is None:
        titulo_panel("Acierto por clase")
        return
    filas = reporte.set_index("clase")
    accuracy = filas.at["Accuracy", "f1"]
    st.markdown(f'<div class="panel-titulo">Acierto por clase <span class="insignia">Accuracy {pct(accuracy, 0)}</span></div>',
                unsafe_allow_html=True)

    cuerpo = "".join(
        f'<tr><td><span class="punto" style="background:{COLOR_CLASE[c]}"></span>{c}</td>'
        + "".join(celda_barra(filas.at[c, k], COLOR_CLASE[c]) for k in ("precision", "recall", "f1"))
        + f'<td class="num">{num(filas.at[c, "alumnos_reales"])}</td></tr>'
        for c in main.CLASES)
    promedios = "".join(
        f'<tr class="resumen"><td>{nombre}</td>'
        + "".join(f'<td><b>{pct(filas.at[nombre, k], 0)}</b></td>' for k in ("precision", "recall", "f1"))
        + f'<td class="num">{num(filas.at[nombre, "alumnos_reales"])}</td></tr>'
        for nombre in ("Promedio macro", "Promedio ponderado"))
    st.markdown('<table class="reporte"><thead><tr><th>Categoría</th><th>Precisión</th><th>Recall</th><th>F1 score</th>'
                f'<th class="num">Alumnos</th></tr></thead><tbody>{cuerpo}{promedios}</tbody></table>', unsafe_allow_html=True)


NOMBRES_VARIABLES = {
    "tasa_aprobacion_1s": "% de cursos aprobados (1er sem.)", "aprobadas_1s": "Cursos aprobados (1er sem.)",
    "pagos_al_dia": "Pagos de matrícula al día", "riesgo_economico": "Deuda o pagos atrasados",
    "pib": "PIB del país (año de ingreso)", "ocupacion_padre": "Ocupación del padre", "ocupacion_madre": "Ocupación de la madre",
    "edad_ingreso": "Edad al ingresar", "nota_1s": "Nota promedio (1er sem.)", "inflacion": "Inflación (año de ingreso)",
    "desempleo": "Desempleo (año de ingreso)", "tasa_evaluacion_1s": "Evaluaciones rendidas por curso",
    "formacion_previa": "Formación previa", "carrera": "Carrera", "becado": "Becado", "deudor": "Deudor",
    "nota_admision": "Nota de admisión", "nota_formacion_previa": "Nota de formación previa",
    "inscritas_1s": "Cursos inscritos (1er sem.)", "evaluaciones_1s": "Evaluaciones (1er sem.)",
    "convalidadas_1s": "Cursos convalidados (1er sem.)", "sin_evaluacion_1s": "Cursos sin evaluación (1er sem.)",
    "sin_carga_1s": "Sin cursos registrados", "modalidad_ingreso": "Modalidad de ingreso", "turno": "Turno",
    "estado_civil": "Estado civil", "orden_preferencia": "Orden de preferencia de la carrera", "desplazado": "Vive fuera de casa",
    "nivel_educativo_madre": "Estudios de la madre", "nivel_educativo_padre": "Estudios del padre",
}


TIPOS_FACTOR = {"Rendimiento académico": "#7c3aed", "Situación económica": "#0ea5e9", "Otros factores": "#c7d2fe"}


def tipo_factor(variable: str) -> str:
    if variable.endswith("_1s"):
        return "Rendimiento académico"
    if variable in ("pagos_al_dia", "riesgo_economico", "becado", "deudor"):
        return "Situación económica"
    return "Otros factores"


def prioridad_factor(puntos: float) -> tuple[str, str]:
    """Qué tan prioritario es atender un factor según sus puntos (cuánto empeora el modelo sin él): (texto, clase CSS)."""
    if puntos >= 5:
        return "Prioridad alta", "alta"
    if puntos >= 1:
        return "Prioridad media", "media"
    return "Prioridad baja", "baja"


def variables_importantes(cuantas: int = 10, tabla: pd.DataFrame | None = None) -> None:
    """¿Qué influye más? Dona con el peso de cada tipo de factor (% del total) + ranking de los factores principales
    en puntos: cuántos puntos de F1 pierde el modelo si se desordena ese dato (importancia por permutación)."""
    if tabla is None:
        tabla = leer(METRICAS, "importancia_variables")
    if tabla is None:
        return
    tabla = tabla.assign(importancia=tabla["importancia"].clip(lower=0))
    tabla["peso"] = tabla["importancia"] / tabla["importancia"].sum()
    tabla["puntos"] = tabla["importancia"] * 100
    tabla["tipo"] = tabla["variable"].map(tipo_factor)
    tabla["nombre"] = tabla["variable"].map(NOMBRES_VARIABLES).fillna(tabla["variable"])
    por_tipo = tabla.groupby("tipo")["peso"].sum().reindex(list(TIPOS_FACTOR)).fillna(0)

    titulo_panel("¿Qué influye más en el abandono?")
    izq, der = st.columns([1, 1.9], gap="large", vertical_alignment="center")
    with izq:
        principal = por_tipo.idxmax()
        fig = go.Figure(go.Pie(labels=por_tipo.index, values=por_tipo.values, hole=0.7, sort=False,
                               marker=dict(colors=list(TIPOS_FACTOR.values()), line=dict(color="#fff", width=3)),
                               textinfo="none", hovertemplate="%{label}: %{percent}<extra></extra>"))
        fig.add_annotation(text=f"<b style='font-size:26px'>{pct(por_tipo.max(), 0)}</b><br>"
                                f"<span style='font-size:11px'>{principal.split()[0].lower()}</span>",
                           showarrow=False, font=dict(color=COLORES["texto"]))
        fig.update_layout(legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
        grafico(fig, 270)
    with der:
        top = tabla.head(cuantas)
        maximo = top["puntos"].max()
        st.markdown('<div class="ranking">' + "".join(
            f'<div class="rk-fila"><span class="rk-num" style="background:{TIPOS_FACTOR[f.tipo]}">{n}</span>'
            f'<div class="rk-cuerpo"><div class="rk-cab"><span>{f.nombre}</span>'
            f'<span class="rk-der"><em class="prio {prioridad_factor(f.puntos)[1]}">{prioridad_factor(f.puntos)[0]}</em>'
            f'<b>{dec(f.puntos, 1)} pts</b></span></div>'
            f'<div class="rk-barra"><div style="width:{f.puntos / maximo * 100:.0f}%;background:{TIPOS_FACTOR[f.tipo]}"></div></div>'
            f'</div></div>'
            for n, f in enumerate(top.itertuples(), start=1)) + "</div>", unsafe_allow_html=True)


def fuga_temporal(tabla: pd.DataFrame | None = None) -> None:
    """Compara el modelo temprano (el que se usa) con uno que hace trampa usando notas del 2º semestre."""
    if tabla is None:
        tabla = leer(METRICAS, "fuga_temporal")
    if tabla is None:
        return
    temprano, con_fuga = tabla.iloc[0], tabla.iloc[1]
    titulo_panel("¿Y si esperamos al 2º semestre?")
    mejora = (con_fuga["recall_abandono"] - temprano["recall_abandono"]) * 100
    st.markdown(f'<div class="comparar"><div class="lado hoy"><small>Hoy · 1er semestre</small>'
                f'<b>{pct(temprano["recall_abandono"], 0)}</b><span>desertores detectados a tiempo</span></div>'
                f'<div class="diferencia">+{mejora:.1f} pts</div>'.replace(".", ",") +
                f'<div class="lado despues"><small>⏱ Con el 2º semestre</small><b>{pct(con_fuga["recall_abandono"], 0)}</b>'
                f'<span>un ciclo tarde para ayudar</span></div></div>', unsafe_allow_html=True)


# Variables numéricas del 1er semestre (sin fuga temporal) para el mapa de correlación.
VARIABLES_CORRELACION = ["nota_formacion_previa", "nota_admision", "edad_ingreso", "inscritas_1s", "aprobadas_1s",
                         "evaluaciones_1s", "nota_1s", "tasa_aprobacion_1s", "tasa_evaluacion_1s",
                         "desempleo", "inflacion", "pib"]


SECCIONES_CORRELACION = [("Rendimiento académico", 9), ("Contexto económico", 3)]


def correlacion_variables(modelo: pd.DataFrame) -> None:
    """Mapa de correlación (Pearson): coral = relación inversa, índigo = relación directa. La intensidad usa
    una curva (no lineal) para que las correlaciones moderadas de este dataset (la mayoría < 0,4) ya se vean
    con color fuerte, en vez de casi blancas. La diagonal (siempre 1,00, no aporta nada) se deja en blanco."""
    columnas = [c for c in VARIABLES_CORRELACION if c in modelo.columns]
    etiquetas = [NOMBRES_VARIABLES.get(c, c) for c in columnas]
    corr = modelo[columnas].corr().to_numpy().copy()
    np.fill_diagonal(corr, np.nan)
    intensidad = np.sign(corr) * np.abs(corr) ** 0.6
    fig = go.Figure(go.Heatmap(
        z=intensidad, x=etiquetas, y=etiquetas, xgap=3, ygap=3, zmin=-1, zmax=1, showscale=False,
        colorscale=[[0, COLORES["abandono"]], [0.5, "#fbfbfc"], [1, COLORES["marca"]]],
        customdata=corr, hovertemplate="%{y} · %{x}<br>Correlación: %{customdata:.2f}<extra></extra>"))
    for i, fila in enumerate(etiquetas):
        for j, columna in enumerate(etiquetas):
            if i == j:
                continue
            oscuro = abs(corr[i, j]) > 0.55
            fig.add_annotation(x=columna, y=fila, showarrow=False, text=dec(corr[i, j], 2),
                               font=dict(color="#fff" if oscuro else COLORES["texto"], size=11))
    # Línea que separa "Rendimiento académico" de "Contexto económico".
    corte = SECCIONES_CORRELACION[0][1] - 0.5
    fig.add_vline(x=corte, line_width=3, line_color="#fff")
    fig.add_hline(y=len(etiquetas) - 1 - corte, line_width=3, line_color="#fff")
    fig.update_layout(xaxis=dict(tickfont=dict(size=12), showgrid=False, tickangle=-35),
                      yaxis=dict(tickfont=dict(size=12), autorange="reversed", showgrid=False))
    grafico(fig, 560)


def atipicos_variables(atipicos: pd.DataFrame) -> None:
    """Variables con más valores atípicos (IQR): mismo ranking numerado con barras que "¿Qué influye más?"
    en Modelos, en vez de un gráfico de Plotly."""
    tabla = atipicos.sort_values("porcentaje", ascending=False).reset_index(drop=True)
    maximo = tabla["porcentaje"].max()
    st.markdown('<div class="ranking">' + "".join(
        f'<div class="rk-fila"><span class="rk-num" style="background:'
        f'{COLORES["abandono"] if n == 1 else COLORES["continua"]}">{n}</span>'
        f'<div class="rk-cuerpo"><div class="rk-cab"><span>{NOMBRES_VARIABLES.get(f.columna, f.columna)}</span>'
        f'<span class="rk-der"><b>{dec(f.porcentaje, 1)} %</b></span></div>'
        f'<div class="rk-barra"><div style="width:{f.porcentaje / maximo * 100:.0f}%;'
        f'background:{COLORES["abandono"] if n == 1 else COLORES["continua"]}"></div></div></div></div>'
        for n, f in enumerate(tabla.itertuples(), start=1)) + "</div>", unsafe_allow_html=True)


def exploratorio() -> None:
    """Pestaña Exploratorio: correlación entre variables numéricas y variables con más valores atípicos,
    con el mismo estilo que el resto del sistema."""
    if not main.ARCHIVO_CLEAN.exists():
        falta("El análisis se genera al procesar los archivos.", "Inicio → Procesar archivos")
        return
    hojas = pd.read_excel(main.ARCHIVO_CLEAN, sheet_name=["dataset_modelo", "atipicos"])
    modelo, atipicos = hojas["dataset_modelo"], hojas["atipicos"]

    columnas = [c for c in VARIABLES_CORRELACION if c in modelo.columns]
    corr = modelo[columnas].corr().to_numpy().copy()
    np.fill_diagonal(corr, 0)
    i, j = np.unravel_index(np.abs(corr).argmax(), corr.shape)
    etiquetas = [NOMBRES_VARIABLES.get(c, c) for c in columnas]
    par_fuerte, valor_fuerte = f"{etiquetas[i]} · {etiquetas[j]}", float(corr[i, j])
    fila_top = atipicos.sort_values("porcentaje").iloc[-1]

    tarjetas([
        tarjeta("Variables analizadas", num(len(columnas)), "", "Numéricas, sin fuga temporal", "lupa", "celeste"),
        tarjeta("Relación más fuerte", dec(valor_fuerte, 2), "", par_fuerte, "tendencia",
                "indigo" if valor_fuerte > 0 else "naranja"),
        tarjeta("Más atípicos", f"{fila_top['porcentaje']:.1f}".replace(".", ","), "%",
                NOMBRES_VARIABLES.get(fila_top["columna"], fila_top["columna"]), "alerta", "dorado"),
    ])

    with panel():
        titulo_panel("Correlación entre variables", "Índigo = relación directa · coral = relación inversa · "
                     "solo variables del 1er semestre, sin fuga temporal")
        correlacion_variables(modelo)

    with panel():
        titulo_panel("Variables con más atípicos", "% de alumnos fuera del rango normal (método IQR)")
        atipicos_variables(atipicos)


def etica() -> None:
    """Pestaña Auditoría ética: ¿el modelo se equivoca igual con todos los grupos?"""
    st.caption("Género, nacionalidad, internacional y necesidades especiales NO entran al modelo; "
               "aquí se revisa que se equivoque igual con todos los grupos.")
    tabla = leer(AUDITORIA)
    if tabla is None:
        falta("Todavía no hay auditoría.", "Inicio → Procesar archivos")
        return
    suficientes = tabla[tabla["muestra_suficiente"] == "Sí"].dropna(subset=["recall_abandono", "falsas_alarmas"])
    if suficientes.empty:
        with panel():
            st.markdown('<div class="vacio"><div class="vacio-icono">👥</div><b>Ningún grupo tiene base suficiente</b>'
                        "Se necesitan 30 alumnos o más por grupo para auditar equidad con estos datos.</div>",
                        unsafe_allow_html=True)
        return

    brechas = suficientes.groupby("atributo")["recall_abandono"].agg(lambda s: s.max() - s.min() if len(s) > 1 else 0)
    atributo_peor, brecha_max = brechas.idxmax(), brechas.max()
    genero = suficientes[suficientes["atributo"] == "Género"].set_index("grupo")["recall_abandono"]
    brecha_genero = abs(genero.iloc[0] - genero.iloc[1]) if len(genero) == 2 else None

    tarjetas([
        tarjeta("Grupos auditados", num(len(suficientes)), "", "Con 30 alumnos o más", "lupa", "celeste"),
        tarjeta("Mayor brecha de recall", pct(brecha_max, 0), "", f"Entre grupos de {atributo_peor}", "alerta",
                "naranja" if brecha_max > 0.10 else "indigo"),
        tarjeta("Brecha de género", pct(brecha_genero, 0) if brecha_genero is not None else "—", "",
                "Recall de abandono, hombres vs. mujeres", "actividad",
                "naranja" if (brecha_genero or 0) > 0.10 else "indigo"),
    ])

    with panel():
        titulo_panel("Recall de abandono por grupo", "Índigo = detecta al desertor · celeste = falsa alarma "
                     "(lo marca sin que abandone) · datos de prueba")
        datos = suficientes.sort_values(["atributo", "recall_abandono"], ascending=[True, False]).copy()
        datos["etiqueta"] = datos["atributo"] + ": " + datos["grupo"].astype(str)
        fig = go.Figure()
        for _, fila in datos.iterrows():
            fig.add_shape(type="line", x0=fila["falsas_alarmas"], x1=fila["recall_abandono"],
                          y0=fila["etiqueta"], y1=fila["etiqueta"], line=dict(color="#e4e4e7", width=3), layer="below")
        fig.add_trace(go.Scatter(x=datos["falsas_alarmas"], y=datos["etiqueta"], mode="markers", name="Falsas alarmas",
                                 marker=dict(color=COLORES["acento"], size=12, line=dict(width=2, color="#fff")),
                                 hovertemplate="%{y}<br>Falsas alarmas: %{x:.0%}<extra></extra>"))
        fig.add_trace(go.Scatter(x=datos["recall_abandono"], y=datos["etiqueta"], mode="markers", name="Recall de abandono",
                                 marker=dict(color=COLORES["marca"], size=12, line=dict(width=2, color="#fff")),
                                 hovertemplate="%{y}<br>Recall de abandono: %{x:.0%}<extra></extra>"))
        fig.update_layout(xaxis=dict(tickformat=".0%", title=None, range=[0, 1]),
                          yaxis=dict(title=None, autorange="reversed"))
        grafico(fig, max(260, 44 * len(datos)))

    with panel():
        titulo_panel("Detalle de todos los grupos", "Los grupos con menos de 30 alumnos no permiten conclusiones")
        colores_atributo = {a: PALETA[i % len(PALETA)] for i, a in enumerate(tabla["atributo"].unique())}
        filas = "".join(
            f'<tr><td><span class="punto" style="background:{colores_atributo[f["atributo"]]}"></span>'
            f'{f["atributo"]}: {f["grupo"]}</td><td class="num">{num(f["alumnos"])}</td>'
            + (celda_barra(f["recall_abandono"], COLORES["marca"]) if pd.notna(f["recall_abandono"]) else "<td>—</td>")
            + (celda_barra(f["falsas_alarmas"], COLORES["acento"]) if pd.notna(f["falsas_alarmas"]) else "<td>—</td>")
            + f'<td>{"✅ Sí" if f["muestra_suficiente"] == "Sí" else "⚪️ No"}</td></tr>'
            for _, f in tabla.iterrows())
        st.markdown('<table class="reporte"><thead><tr><th>Grupo</th><th class="num">Alumnos</th>'
                    "<th>Recall de abandono</th><th>Falsas alarmas</th><th>Muestra suficiente</th></tr></thead>"
                    f"<tbody>{filas}</tbody></table>", unsafe_allow_html=True)


# ── 7.6 Datos ──────────────────────────────────────────────────────────────────────────────────────
HOJAS_LIMPIAS = {
    "estudiantes": "Un alumno por fila, con nombres en vez de códigos",
    "rendimiento_semestral": "Cursos y notas de cada semestre (2 filas por alumno)",
    "contexto_economico": "Desempleo, inflación y PIB del año de ingreso",
    "estado_academico": "Estado del 1er y 2º semestre de cada alumno",
    "dataset_modelo": "Lo único que ve el modelo: sin 2º semestre ni datos sensibles",
    "rechazados": "Filas descartadas y el motivo",
    "imputaciones": "Datos vacíos que se completaron",
    "atipicos": "Valores extremos detectados (método IQR)",
}


def datos_pagina() -> None:
    """Pantalla Datos: resumen del dataset cargado, tablas limpias y descargas."""
    encabezado("Datos", accion=boton_procesar if puede_procesar() else None)
    if not main.ARCHIVO_CLEAN.exists():
        falta("Todavía no hay datos procesados.", "Procesar archivos")
        return

    hojas = pd.ExcelFile(main.ARCHIVO_CLEAN).sheet_names
    validos = len(leer(main.ARCHIVO_CLEAN, "estudiantes"))
    rechazados = len(leer(main.ARCHIVO_CLEAN, "rechazados"))
    imputados = int(leer(main.ARCHIVO_CLEAN, "imputaciones")["valores_imputados"].sum()) if "imputaciones" in hojas else 0
    atipicos = int(leer(main.ARCHIVO_CLEAN, "atipicos")["alumnos_atipicos"].sum()) if "atipicos" in hojas else 0
    csv = next(iter(sorted(main.RAW.glob("*.csv"))), None)
    tarjetas([
        tarjeta("Archivo cargado", csv.name if csv else "—", "", f"{csv.stat().st_size / 1024:,.0f} KB".replace(",", " ") if csv else "",
                "archivo", "indigo"),
        tarjeta("Registros válidos", num(validos), "alumnos", f"de {num(validos + rechazados)} leídos", "check", "celeste"),
        tarjeta("Rechazados", num(rechazados), "filas", "Valores imposibles o sin Objetivo", "x_circulo", "naranja"),
        tarjeta("Valores imputados", num(imputados), "datos", "Vacíos completados (mediana / moda)", "lapiz", "violeta"),
        tarjeta("Valores atípicos", num(atipicos), "datos", "Limitados para el modelo (IQR)", "alerta", "dorado"),
    ])

    with panel():
        titulo_panel("Datos limpios", "data/clean/estudiantes_limpios.xlsx · elige una hoja")
        hoja = st.segmented_control("Hoja", [h for h in HOJAS_LIMPIAS if h in hojas], default="estudiantes",
                                    label_visibility="collapsed") or "estudiantes"
        tabla = leer(main.ARCHIVO_CLEAN, hoja)
        st.caption(f"{HOJAS_LIMPIAS[hoja]} · {num(len(tabla))} filas · {len(tabla.columns)} columnas")
        st.dataframe(tabla, hide_index=True, height=380, width="stretch")

    with panel():
        titulo_panel("Descargas", "Archivos generados por el sistema")
        reportes()

    if puede_procesar() and csv and st.button("Borrar datos y empezar de nuevo", icon=":material/restart_alt:",
                                              help="Borra el dataset subido y todos los resultados."):
        csv.unlink()
        _limpiar_resultados()
        registrar(st.session_state["usuario"]["usuario"], "Reinicio del proceso")
        st.rerun()


def reportes() -> None:
    """Lista de archivos generados: ícono, nombre, qué contiene y su tamaño, con el botón de descarga aparte."""
    archivos = [
        ("Catálogos", "Códigos → nombres (carrera, ocupación…)", main.RAW / "catalogos.xlsx"),
        ("Datos limpios", "8 hojas: estudiantes, rendimiento, imputaciones, atípicos…", main.ARCHIVO_CLEAN),
        ("Predicciones de riesgo", "Probabilidad y clasificación de cada alumno", PRED),
        ("Métricas de modelos", "Comparación de los 3 modelos y la política", METRICAS),
        ("Auditoría ética", "Equidad del modelo por grupos", AUDITORIA),
    ]
    icono = (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
             f'stroke-linejoin="round">{ICONOS["archivo"]}</svg>')
    for nombre, descripcion, ruta in archivos:
        existe = ruta.exists()
        izq, der = st.columns([5, 1], vertical_alignment="center")
        tamano = f"{ruta.stat().st_size / 1024:,.0f} KB".replace(",", " ") if existe else "Aún no generado"
        izq.markdown(f'<div class="fila-lista{"" if existe else " fila-pendiente"}"><div class="fila-icono">{icono}</div>'
                     f'<div class="fila-cuerpo"><div class="fila-titulo">{nombre}</div>'
                     f'<div class="fila-sub">{descripcion} · {tamano}</div></div></div>', unsafe_allow_html=True)
        if existe:
            if der.download_button("Descargar", ruta.read_bytes(), ruta.name, key=ruta.name, icon=":material/download:"):
                registrar(st.session_state["usuario"]["usuario"], "Descarga", ruta.name)


# ── 7.7 Usuarios ───────────────────────────────────────────────────────────────────────────────────


def usuarios() -> None:
    """Pantalla Usuarios (solo admin): crear cuentas, activarlas y ver la bitácora."""
    encabezado("Usuarios")
    izq, der = st.columns([1, 1.4])
    with izq:
        with st.form("nuevo_usuario", clear_on_submit=True):
            titulo_panel("Nuevo usuario")
            nombre = st.text_input("Nombre completo")
            cuenta = st.text_input("Usuario")
            rol = st.selectbox("Rol", ROLES, index=2,
                               help="admin: todo · analista: datos y modelos · tutor: consulta estudiantes")
            clave = st.text_input("Contraseña (mínimo 8 caracteres)", type="password")
            if st.form_submit_button("Crear", width="stretch"):
                try:
                    crear_usuario(cuenta, nombre, rol, clave)
                    registrar(st.session_state["usuario"]["usuario"], "Usuario creado", f"{cuenta} ({rol})")
                    st.success(f"Usuario {cuenta} creado.")
                except Exception as error:
                    st.error(f"No se pudo crear: {error}")
    with der, panel():
        titulo_panel("Cuentas")
        insignia_rol = {"admin": "etq-violeta", "analista": "etq-cielo", "tutor": "etq-gris"}
        for u in listar_usuarios():
            iniciales = "".join(p[0] for p in u["nombre"].split()[:2]).upper()
            a, b = st.columns([3, 1], vertical_alignment="center")
            a.markdown(f'<div class="fila-lista"><div class="avatar">{iniciales}</div>'
                       f'<div class="fila-cuerpo"><div class="fila-titulo">{u["nombre"]}</div>'
                       f'<div class="fila-sub">{u["usuario"]} &nbsp; '
                       f'<span class="etq {insignia_rol.get(u["rol"], "etq-gris")}">{u["rol"]}</span></div></div></div>',
                       unsafe_allow_html=True)
            if u["usuario"] != st.session_state["usuario"]["usuario"]:
                activo = b.toggle("Activo", bool(u["activo"]), key=f"activo_{u['usuario']}")
                if activo != bool(u["activo"]):
                    cambiar_estado_usuario(u["usuario"], activo)
                    registrar(st.session_state["usuario"]["usuario"], "Usuario " + ("activado" if activo else "desactivado"), u["usuario"])
                    st.rerun()
    with panel():
        titulo_panel("Bitácora", "Últimas 200 acciones")
        st.dataframe(pd.DataFrame(leer_bitacora()), hide_index=True, width="stretch", height=300)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# PARTE 8 · INICIO DE LA APP
# Si no hay sesión, solo se muestra el login. Si la hay, el menú depende del rol del usuario.
# ══════════════════════════════════════════════════════════════════════════════════════════════════
# 1. ¿Hay alguien conectado? Si no, solo se muestra el login.
datos_usuario = usuario()
if not datos_usuario:
    st.navigation([st.Page(pantalla_login, title="Ingresar", icon=":material/login:")], position="hidden").run()
    st.stop()

# 2. Menú lateral con el logo y el usuario conectado.
barra_lateral(datos_usuario)

# 3. Pantallas según el rol: todos ven las 4 primeras; admin y analista, también Análisis y Datos;
#    solo admin ve Usuarios.
rol = datos_usuario["rol"]
paginas = [st.Page(inicio, title="Inicio", icon=":material/space_dashboard:", default=True),
           st.Page(estudiantes, title="Estudiantes", icon=":material/groups:"),
           st.Page(carreras, title="Carreras", icon=":material/account_balance:"),
           st.Page(evaluar, title="Evaluar alumno", icon=":material/psychology:")]
if rol in ("admin", "analista"):
    paginas += [st.Page(analisis_pagina, title="Análisis", icon=":material/monitoring:"),
                st.Page(datos_pagina, title="Datos", icon=":material/table_chart:")]
if rol == "admin":
    paginas.append(st.Page(usuarios, title="Usuarios", icon=":material/admin_panel_settings:"))

# 4. Mostrar la pantalla elegida en el menú.
st.navigation(paginas).run()
