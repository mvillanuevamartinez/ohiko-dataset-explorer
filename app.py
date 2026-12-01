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

tab1, tab2, tab3, tab4 = st.tabs(['🗂️ Datasets', '📊 Muestras y desbalanceo', '📐 Variables y señales', '🔬 MIMII'])

with tab1:
    st.subheader('Comparación general')
    # Vista resumida para facilitar la comparación; los datos originales
    # permanecen intactos en data/datasets.csv y en el detalle inferior.
    machines_short = {
        'MIMII': '4 tipos industriales',
        'MIMII-DUE': '5 tipos industriales',
        'MIMII-DG': '5 tipos industriales',
        'ToyADMOS': '3 máquinas en miniatura',
        'ToyADMOS2': 'Máquinas en miniatura',
        'CWRU Bearing': 'Rodamientos',
        'Paderborn Bearing': 'Rodamientos 6203',
    }
    context_short = {
        'MIMII': 'Grabaciones con ruido de fábrica',
        'MIMII-DUE': 'Ensayos con cambios operativos',
        'MIMII-DG': 'Benchmark de generalización',
        'ToyADMOS': 'Máquinas en entorno controlado',
        'ToyADMOS2': 'Máquinas en entorno controlado',
        'CWRU Bearing': 'Banco de ensayos universitario',
        'Paderborn Bearing': 'Banco de pruebas universitario',
    }
    comparison = filtered.copy()
    comparison['maquinas_resumen'] = comparison['dataset'].map(machines_short).fillna(comparison['maquinas'])
    comparison['contexto_resumen'] = comparison['dataset'].map(context_short).fillna(comparison['origen_maquinas'])
    show_cols = ['dataset', 'maquinas_resumen', 'tipo_senal', 'formato',
                 'contexto_resumen', 'clases', 'condiciones', 'organizacion',
                 'unidad_analisis', 'desbalanceo']
    st.caption('Vista resumida: consulta el detalle inferior para ver los tipos concretos de máquinas y el contexto completo.')
    st.dataframe(
        comparison[show_cols], hide_index=True, use_container_width=True,
        height=330,
        column_config={
            'dataset': st.column_config.TextColumn('Dataset', width='medium'),
            'maquinas_resumen': st.column_config.TextColumn('Máquinas', width='medium', help='Resumen. El listado completo aparece en el detalle de cada dataset.'),
            'tipo_senal': st.column_config.TextColumn('Señal', width='small'),
            'formato': st.column_config.TextColumn('Formato', width='small'),
            'contexto_resumen': st.column_config.TextColumn('Contexto de origen', width='medium'),
            'clases': st.column_config.TextColumn('Clases', width='medium'),
            'condiciones': st.column_config.TextColumn('Condiciones', width='medium'),
            'organizacion': st.column_config.TextColumn('Organización', width='medium'),
            'unidad_analisis': st.column_config.TextColumn('Unidad', width='small'),
            'desbalanceo': st.column_config.TextColumn('Desbalanceo', width='medium'),
        },
    )
    st.subheader('Distribución por tipo de señal')
    if len(filtered):
        st.bar_chart(filtered['tipo_senal'].value_counts(), x_label='Señal', y_label='Número de datasets')
    st.subheader('Detalle de un dataset')
    if not filtered.empty:
        name = st.selectbox('Selecciona el dataset', filtered['dataset'].tolist())
        record = filtered.loc[filtered['dataset'] == name].iloc[0]
        st.markdown(f"**{record['dataset']}** — {record['descripcion']}")
        a, b = st.columns(2)
