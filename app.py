import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="OHIKO | Dataset Explorer", page_icon="🧪", layout="wide")
ROOT = Path(__file__).parent

@st.cache_data
def read_data():
    ds = pd.read_csv(ROOT / 'data' / 'datasets.csv', keep_default_na=False)
    samples = pd.read_csv(ROOT / 'data' / 'samples.csv', keep_default_na=False)
    variables = pd.read_csv(ROOT / 'data' / 'variables.csv', keep_default_na=False)
    return ds, samples, variables

ds, samples, variables = read_data()

st.title("OHIKO · Dataset Explorer")
st.caption("Inventario y caracterización de datasets industriales candidatos · No incluye los audios ni señales brutas")

with st.sidebar:
    st.header("Filtros")
    signal_options = ['Todos'] + sorted(ds['tipo_senal'].unique().tolist())
    signal = st.selectbox('Tipo de señal', signal_options)
    search = st.text_input('Buscar dataset o máquina', placeholder='Ej. valve, Paderborn...')
    st.divider()
    st.info('Los valores «Pendiente» indican que no se han verificado. Las cifras de máquinas o rodamientos no son equivalentes a filas de una tabla.')

filtered = ds.copy()
if signal != 'Todos':
    filtered = filtered[filtered['tipo_senal'] == signal]
if search:
    mask = (filtered['dataset'].str.contains(search, case=False, na=False)
            | filtered['maquinas'].str.contains(search, case=False, na=False))
    filtered = filtered[mask]

c1, c2, c3 = st.columns(3)
c1.metric('Datasets visibles', len(filtered))
c2.metric('Con señal acústica', int(filtered['tipo_senal'].eq('Audio').sum()))
c3.metric('Con vibración', int(filtered['tipo_senal'].str.contains('Vibración').sum()))

tab1, tab2, tab3 = st.tabs(['🗂️ Catálogo', '📊 Muestras y desbalanceo', '📐 Variables y señales'])

with tab1:
    st.subheader('Comparación general')
    cols = ['dataset', 'organizacion', 'origen_maquinas', 'maquinas', 'tipo_senal',
            'formato', 'unidad_analisis', 'n_muestras', 'n_variables_originales',
            'clases', 'desbalanceo', 'condiciones', 'estado_revision']
    st.dataframe(filtered[cols], hide_index=True, use_container_width=True)
    st.subheader('Distribución por tipo de señal')
    if len(filtered):
        st.bar_chart(filtered['tipo_senal'].value_counts(), x_label='Señal', y_label='Número de datasets')
    st.subheader('Detalle de un dataset')
    if not filtered.empty:
        name = st.selectbox('Selecciona el dataset', filtered['dataset'].tolist())
        record = filtered.loc[filtered['dataset'] == name].iloc[0]
        st.markdown(f"**{record['dataset']}** — {record['descripcion']}")
        a, b = st.columns(2)
        with a:
            st.write(f"**Origen / contexto:** {record['origen_maquinas']}")
            st.write(f"**Máquinas:** {record['maquinas']}")
            st.write(f"**Señal:** {record['tipo_senal']}")
            st.write(f"**Formato:** {record['formato']}")
        with b:
            st.write(f"**Unidad de análisis:** {record['unidad_analisis']}")
            st.write(f"**Nº muestras:** {record['n_muestras']}")
            st.write(f"**Nº variables originales:** {record['n_variables_originales']}")
            st.write(f"**Desbalanceo:** {record['desbalanceo']}")
        st.write(f"**Condiciones:** {record['condiciones']}")
        st.write(f"**Estado de revisión:** {record['estado_revision']}")
        if record['fuente_url'].startswith('https://'):
            st.link_button('Abrir fuente oficial', record['fuente_url'])

with tab2:
    st.subheader('Recuentos por subconjunto')
    st.caption('No sumar registros de categorías distintas (archivos, rodamientos y grabaciones). Los recuentos se mantienen separados por unidad.')
    subset_names = filtered['dataset'].tolist()
    sdf = samples[samples['dataset'].isin(subset_names)].copy()
    st.dataframe(sdf, hide_index=True, use_container_width=True)
    if len(sdf):
        st.download_button('Descargar desglose CSV', sdf.to_csv(index=False).encode('utf-8-sig'),
                           file_name='ohiko_muestras.csv', mime='text/csv')

with tab3:
    st.subheader('Variables, señales y metadatos')
    st.caption('Se distinguen las señales reales, los metadatos deducidos del nombre y las variables propuestas para el futuro inventario.')
    vdf = variables[variables['dataset'].isin(filtered['dataset'])].copy()
    st.dataframe(vdf, hide_index=True, use_container_width=True)
    if len(vdf):
        st.download_button('Descargar variables CSV', vdf.to_csv(index=False).encode('utf-8-sig'),
                           file_name='ohiko_variables.csv', mime='text/csv')

st.divider()
st.caption('Para editar el catálogo, actualiza los CSV de la carpeta data/ en GitHub. Streamlit volverá a publicar los cambios.')
