# Riesgo académico y deserción estudiantil

Predicción de deserción con Machine Learning en Python/Streamlit · Sistemas Inteligentes 2026-II · Proyecto 02.
Dataset: UCI 697 "Predict Students' Dropout and Academic Success" (4 424 alumnos, 37 columnas).

## Flujo

```
data/raw/ ──► main.py ──► data/clean/ ──► analisis.py ──► data/resultados/ + modelos/ ──► app.py
               (ETL)                      (ML + reglas)                                    (interfaz)
```

| Archivo | Qué hace |
|---|---|
| `main.py` | ETL: crea los catálogos si faltan, valida las 37 columnas, anonimiza (EST-00001), traduce al español, imputa vacíos, trata atípicos y guarda 8 hojas en `data/clean/` |
| `analisis.py` | ydata-profiling, 3 modelos (Regresión Logística baseline, Árbol de Decisión, Random Forest), política de métricas, fuga temporal, auditoría ética, reglas de negocio R01–R06 y predicciones |
| `app.py` | Interfaz Streamlit: login y bitácora (SQLite + bcrypt), menú por rol, dashboard |

## Uso

```bash
cd /var/www/webserver/desercion_estudiantil
setsid nohup .venv/bin/streamlit run app.py > data/streamlit.log 2>&1 < /dev/null &   # iniciar
pkill -f "streamlit run app.py"                                                      # detener
```

Abrir `http://<IP-del-servidor>:8501`.

Desde la terminal también se puede: `.venv/bin/python main.py` y `.venv/bin/python analisis.py [--sin-perfil]`.
Nuevos usuarios: desde la pantalla **Usuarios** (rol admin).

`.htaccess` impide que Apache sirva esta carpeta (datos, base de usuarios y código).
