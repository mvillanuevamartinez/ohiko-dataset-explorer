# OHIKO Dataset Explorer

Aplicación Streamlit para consultar y comparar **metadatos** de siete datasets industriales candidatos de OHIKO. No subas audios ni documentos de uso interno al repositorio público.

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publicar en Streamlit Community Cloud

1. Crea un repositorio en GitHub (público SOLO si el contenido es publicable).
2. Sube `app.py`, `requirements.txt` y la carpeta `data` con sus tres CSV.
3. En https://share.streamlit.io selecciona **Create app > Deploy a public app from GitHub**.
4. Selecciona tu repositorio, rama `main` y archivo principal `app.py`.
5. Pulsa **Deploy**.

## Actualización del catálogo

Edita `data/datasets.csv`, `data/samples.csv` y `data/variables.csv` desde GitHub. Cada fila debe describir una unidad de análisis explícita; no mezcles números de rodamientos con números de grabaciones.

Los valores `Pendiente` no son cero. El código y los archivos incluyen únicamente información pública básica y algunas cifras vistas en capturas previas; verifica todos los recuentos antes de usarlos en entregables formales.
