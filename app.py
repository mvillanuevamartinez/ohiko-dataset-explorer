import pandas as pd
import altair as alt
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

tab1, tab2, tab3, tab4 = st.tabs(['🗂️ Catálogo', '📊 Muestras y desbalanceo', '📐 Variables y señales', '🔬 MIMII · Análisis real'])

with tab1:
    st.subheader('Comparación general')
    # Vista resumida para facilitar la comparación; los datos originales
    # permanecen intactos en data/datasets.csv y en el detalle inferior.
    # Mostrar los tipos concretos en lugar de la cantidad de máquinas.
    # Los nombres proceden del inventario y se presentan con separadores
    # legibles; no se modifican los CSV ni los detalles del dataset.
    machines_display = {
        'MIMII': 'Ventiladores  ·  Bombas  ·  Válvulas  ·  Deslizadores',
        'MIMII-DUE': 'Ventiladores  ·  Bombas  ·  Válvulas  ·  Deslizadores  ·  Engranajes',
        'MIMII-DG': 'Ventiladores  ·  Rodamientos  ·  Engranajes  ·  Deslizadores  ·  Válvulas',
        'ToyADMOS': 'ToyCar  ·  ToyConveyor  ·  ToyTrain',
        'ToyADMOS2': 'Máquinas en miniatura (tipos pendientes de verificar)',
        'CWRU Bearing': 'Rodamientos',
        'Paderborn Bearing': 'Rodamientos de bolas 6203',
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
    comparison['maquinas_resumen'] = comparison['dataset'].map(machines_display).fillna(comparison['maquinas'].str.replace(';', '  · ', regex=False))
    comparison['contexto_resumen'] = comparison['dataset'].map(context_short).fillna(comparison['origen_maquinas'])
    show_cols = ['dataset', 'maquinas_resumen', 'tipo_senal', 'formato',
                 'contexto_resumen', 'clases', 'condiciones', 'organizacion',
                 'unidad_analisis', 'desbalanceo']
    st.caption('Tipos de máquinas de cada dataset. Desliza la tabla horizontalmente si necesitas ver otras columnas; el detalle inferior conserva el contexto completo.')
    st.dataframe(
        comparison[show_cols], hide_index=True, use_container_width=True,
        height=330,
        column_config={
            'dataset': st.column_config.TextColumn('Dataset', width='medium'),
            'maquinas_resumen': st.column_config.TextColumn('Máquinas', width=480, help='Tipos concretos de máquinas documentados para cada dataset.'),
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
    st.subheader('Muestras y desbalanceo')
    st.caption(
        'Compara el número de registros normales y anómalos dentro de cada subconjunto. '
        'Los porcentajes se refieren exclusivamente a la fila indicada, no necesariamente al dataset completo.'
    )
    subset_names = filtered['dataset'].tolist()
    sdf = samples[samples['dataset'].isin(subset_names)].copy()

    st.markdown('#### Visualización de clases')
    st.caption(
        'Selecciona un dataset y una unidad de recuento para evitar comparar grabaciones, '
        'mediciones y rodamientos como si fueran lo mismo. '
        'Solo aparecen en el gráfico las filas con recuentos de ambas clases disponibles.'
    )
    if sdf.empty:
        st.info('No hay información de muestras para los filtros seleccionados.')
    else:
        options = sdf['dataset'].drop_duplicates().tolist()
        selected_dataset = st.selectbox('Dataset', options, key='samples_dataset')
        ds_rows = sdf[sdf['dataset'] == selected_dataset].copy()
        units = ds_rows['unidad'].drop_duplicates().tolist()
        selected_unit = st.selectbox('Unidad de recuento', units, key='samples_unit')
        subset_rows = ds_rows[ds_rows['unidad'] == selected_unit].copy()
        for col in ['total', 'normales', 'anomalas', 'porcentaje_anomalias']:
            subset_rows[col + '_num'] = pd.to_numeric(subset_rows[col], errors='coerce')
        valid = subset_rows.dropna(subset=['normales_num', 'anomalas_num']).copy()
        omitted = len(subset_rows) - len(valid)
        if omitted:
            st.info(f'{omitted} subconjunto(s) no aparecen en el gráfico porque falta el desglose por clases.')
        if valid.empty:
            st.warning('Todavía no hay recuentos normal/anómalo completos para esta selección.')
        else:
            valid['etiqueta'] = valid['subconjunto'].astype(str)
            plot_data = valid.melt(
                id_vars=['etiqueta', 'procedencia_y_alcance'],
                value_vars=['normales_num', 'anomalas_num'],
                var_name='estado', value_name='cantidad'
            )
            plot_data['estado'] = plot_data['estado'].map({'normales_num': 'Normal', 'anomalas_num': 'Anómala'})
            mode = st.radio('Mostrar', ['Cantidad de registros', 'Distribución porcentual'],
                            horizontal=True, key='samples_chart_mode')
            chart = alt.Chart(plot_data).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y('etiqueta:N', title='Subconjunto', sort=None, axis=alt.Axis(labelLimit=340)),
                color=alt.Color('estado:N', title='Estado',
                                scale=alt.Scale(domain=['Normal', 'Anómala'], range=['#287E72', '#D18B45'])),
                tooltip=[
                    alt.Tooltip('etiqueta:N', title='Subconjunto'),
                    alt.Tooltip('estado:N', title='Estado'),
                    alt.Tooltip('cantidad:Q', title='Registros', format=',.0f'),
                    alt.Tooltip('procedencia_y_alcance:N', title='Alcance de los datos'),
                ]
            )
            if mode == 'Distribución porcentual':
                chart = chart.encode(x=alt.X('sum(cantidad):Q', stack='normalize',
                                              axis=alt.Axis(format='%'), title='Proporción de registros'))
            else:
                chart = chart.encode(x=alt.X('sum(cantidad):Q', stack='zero', title='Número de registros'))
            st.altair_chart(chart.properties(height=max(130, 65 * len(valid))), use_container_width=True)
            st.caption(
                'Interpretación: una barra corresponde a un subconjunto, no necesariamente a todo el dataset. '
                'Por ejemplo, una carpeta que contiene solo fallos mostrará un 100 % anómalo, '
                'sin que ello describa el desbalanceo global.'
            )

    st.markdown('#### Tabla de recuentos')
    st.caption('Pasa el cursor por cada encabezado para ver qué significa. «Pendiente» significa que no se ha verificado el dato.')
    st.dataframe(
        sdf, hide_index=True, use_container_width=True,
        column_config={
            'dataset': st.column_config.TextColumn('Dataset', help='Nombre del conjunto de datos.'),
            'subconjunto': st.column_config.TextColumn('Subconjunto', width='medium', help='Carpeta, sección o parte concreta analizada.'),
            'maquina_o_estado': st.column_config.TextColumn('Máquina / estado', help='Equipo o condición que representa esta fila.'),
            'unidad': st.column_config.TextColumn('Unidad', help='Qué se cuenta: WAV, MAT o rodamientos.'),
            'total': st.column_config.TextColumn('Total', help='Número de unidades del subconjunto.'),
            'normales': st.column_config.TextColumn('Normales', help='Unidades sin fallo registrado.'),
            'anomalas': st.column_config.TextColumn('Anómalas', help='Unidades con fallo registrado.'),
            'porcentaje_anomalias': st.column_config.TextColumn('% anomalías', help='Anómalas / total × 100, dentro del subconjunto.'),
            'procedencia_y_alcance': st.column_config.TextColumn('Fuente y alcance', width='large',
                help='Origen de la cifra y límites de lo que representa.'),
        },
    )
    with st.expander('¿Qué significa cada columna?'):
        st.markdown(
            '**Dataset:** conjunto de datos.  \n'
            '**Subconjunto:** parte concreta que se ha contado.  \n'
            '**Máquina / estado:** tipo de equipo o estado registrado.  \n'
            '**Unidad:** archivos WAV, mediciones MAT o rodamientos.  \n'
            '**Total:** elementos de esa parte.  \n'
            '**Normales:** elementos sin fallo.  \n'
            '**Anómalas:** elementos con fallo.  \n'
            '**% anomalías:** proporción de fallos en esa parte.  \n'
            '**Fuente y alcance:** de dónde sale la cifra y a qué se limita.'
        )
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

with tab4:
    st.subheader('MIMII · Análisis de archivos originales')
    st.caption('Resultados generados localmente a partir de ZIP oficiales, sin subir archivos WAV a GitHub. Este módulo muestra únicamente los ZIP que se hayan procesado.')
    analysis_path = ROOT / 'data' / 'mimii_by_group.csv'
    zip_path = ROOT / 'data' / 'mimii_by_zip.csv'
    if not analysis_path.exists() or not zip_path.exists():
        st.info('Todavía no se han importado resultados del analizador. Ejecuta scripts/analyze_mimii.py en tu equipo y sube los CSV generados a la carpeta data/ del repositorio.')
    else:
        mg = pd.read_csv(analysis_path)
        mz = pd.read_csv(zip_path)
        nzip = len(mz)
        nnormal = int(mg['normal'].sum()) if len(mg) else 0
        nabnormal = int(mg['abnormal'].sum()) if len(mg) else 0
        total = nnormal + nabnormal
        k1, k2, k3, k4 = st.columns(4)
        k1.metric('ZIP procesados', f'{nzip} / 12')
        k2.metric('Grabaciones etiquetadas', f'{total:,}')
        k3.metric('Normales', f'{nnormal:,}')
        k4.metric('Anómalas', f'{nabnormal:,}')
        if nzip < 12:
            st.warning(f'Resultados parciales: se han procesado {nzip} de los 12 ZIP del dataset. No representan la distribución global de MIMII.')
        else:
            st.success('Se han procesado los 12 ZIP previstos; verificar las advertencias del analizador antes de considerar completo el inventario.')
        if total:
            st.metric('Porcentaje anómalo (ZIP analizados)', f'{100 * nabnormal / total:.2f} %')
            st.caption('Estos recuentos suman versiones WAV con diferentes niveles de SNR. No se deben interpretar como grabaciones independientes.')
            snr_totals = mg.groupby('snr_db')[['wav_total', 'normal', 'abnormal']].sum()
            if set([-6, 0, 6]).issubset(set(snr_totals.index)) and snr_totals.nunique().max() == 1:
                base = snr_totals.loc[0]
                st.info(f"Cada SNR incluye {int(base['wav_total']):,} WAV: {int(base['normal']):,} normales y {int(base['abnormal']):,} anómalos. Los 54.057 WAV de los tres SNR corresponden a versiones de una colección base de 18.019 grabaciones; no son 54.057 ejemplos independientes.")
        warnings_path = ROOT / 'data' / 'mimii_warnings.csv'
        if warnings_path.exists():
            warnings = pd.read_csv(warnings_path)
            if warnings.empty:
                st.success('El analizador no ha registrado incidencias en los ZIP inspeccionados.')
            else:
                st.warning(f'Se han registrado {len(warnings)} incidencias. Revisa mimii_warnings.csv.')

        st.subheader('Distribución por máquina, ID y nivel de ruido')
        snrs = sorted(mg['snr_db'].dropna().unique().tolist())
        selected_snrs = st.multiselect('Nivel SNR (dB)', snrs, default=snrs, key='mimii_snr')
        machine_opts = sorted(mg['machine_type'].dropna().unique().tolist())
        selected_machines = st.multiselect('Máquinas', machine_opts, default=machine_opts, key='mimii_machines')
        sub = mg[mg['snr_db'].isin(selected_snrs) & mg['machine_type'].isin(selected_machines)].copy()
        st.dataframe(sub, use_container_width=True, hide_index=True)
        if len(sub):
            by_machine = sub.groupby('machine_type')[['normal', 'abnormal']].sum()
            st.bar_chart(by_machine, x_label='Máquina', y_label='Grabaciones WAV')
        st.subheader('Archivos ZIP procesados')
        st.dataframe(mz, use_container_width=True, hide_index=True)
        st.download_button('Descargar desglose MIMII', mg.to_csv(index=False).encode('utf-8-sig'),
                           file_name='mimii_by_group.csv', mime='text/csv')

st.divider()
st.caption('Para editar el catálogo, actualiza los CSV de la carpeta data/ en GitHub. Streamlit volverá a publicar los cambios.')

