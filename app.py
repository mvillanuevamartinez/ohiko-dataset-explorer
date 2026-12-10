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

# CWRU: completar el catálogo con el inventario real de descargas.
# Los archivos MAT son mediciones, NO ventanas ni muestras independientes de entrenamiento.
@st.cache_data
def read_cwru_inventory():
    p = ROOT / 'data' / 'cwru_download_manifest.csv'
    if not p.exists():
        return None
    df = pd.read_csv(p, keep_default_na=False)
    needed = {'estado', 'grupo', 'archivo'}
    if not needed.issubset(df.columns):
        return None
    success = df[df['estado'].isin(['YA_EXISTIA', 'DESCARGADO'])].copy()
    return {'total_links': len(df), 'downloaded_faults': len(success),
            'download_errors': len(df) - len(success), 'by_group': success.groupby('grupo').size().to_dict()}

cwru_inventory = read_cwru_inventory()
if cwru_inventory is not None:
    mask_cwru = ds['dataset'].eq('CWRU Bearing')
    # 4 registros normales se descargaron manualmente y se comprobaron en captura.
    # No figuran en el manifiesto automatizado.
    normal_files = 4
    fault_files = cwru_inventory['downloaded_faults']
    mat_files = normal_files + fault_files
    ds.loc[mask_cwru, 'n_muestras'] = f'{mat_files} archivos MAT (ventanas: Pendiente)'
    ds.loc[mask_cwru, 'desbalanceo'] = 'Pendiente por ventanas; archivos: 4 normales / ' + str(fault_files) + ' con fallos'
    ds.loc[mask_cwru, 'n_variables_originales'] = 'Señales DE, FE, BA y RPM según archivo; dimensiones por MAT en análisis real'
    ds.loc[mask_cwru, 'condiciones'] = '0–3 HP; ≈1730–1797 rpm; 12k/48k Hz; fallos IR, B y OR'
    ds.loc[mask_cwru, 'estado_revision'] = ('Inventario MAT: ' + str(fault_files) + '/' +
                    str(cwru_inventory['total_links']) + ' fallos descargados; 4 normales comprobados en captura')

# DCASE: resultados reales de los WAV identificados en el inventario local.
# Los recuentos se refieren a los archivos procesados, no necesariamente a todas
# las ediciones/versiones que existen en los repositorios originales.
@st.cache_data
def read_dcase_inventory():
    p = ROOT / 'data' / 'dcase_by_group.csv'
    if not p.exists():
        return None
    frame = pd.read_csv(p, dtype={'section': str}, keep_default_na=False)
    expected = {'dataset', 'machine_type', 'section', 'domain', 'split', 'label', 'n_files'}
    if not expected.issubset(frame.columns):
        return None
    frame['n_files'] = pd.to_numeric(frame['n_files'], errors='coerce')
    return frame.dropna(subset=['n_files']).copy()

dcase_inventory = read_dcase_inventory()
if dcase_inventory is not None:
    for ds_name in ('MIMII-DUE', 'MIMII-DG'):
        part = dcase_inventory[dcase_inventory['dataset'] == ds_name]
        if part.empty:
            continue
        normal_count = int(part.loc[part['label'] == 'normal', 'n_files'].sum())
        anomaly_count = int(part.loc[part['label'] == 'anomaly', 'n_files'].sum())
        unknown_count = int(part.loc[~part['label'].isin(['normal', 'anomaly']), 'n_files'].sum())
        total_count = int(part['n_files'].sum())
        mask = ds['dataset'].eq(ds_name)
        ds.loc[mask, 'n_muestras'] = f'{total_count:,} WAV inventariados'.replace(',', '.')
        ds.loc[mask, 'desbalanceo'] = (
            f'Inventario WAV: {normal_count:,} normales / {anomaly_count:,} anómalos'
            + (f' / {unknown_count:,} sin etiqueta' if unknown_count else '')
        ).replace(',', '.')
        ds.loc[mask, 'estado_revision'] = 'Inventario WAV local mediante analyze_dcase.py (nombres de archivo)'

# ToyADMOS: inventario por rutas dentro del archivo oficial ToyCar.7z.
# Los WAV EnvironmentalNoise son ruido auxiliar, no etiquetas normal/anómalo.
@st.cache_data
def read_toyadmos_inventory():
    p = ROOT / 'data' / 'toyadmos_by_group.csv'
    if not p.exists():
        return None
    frame = pd.read_csv(p, keep_default_na=False, encoding='utf-8-sig')
    required = {'dataset', 'machine_type', 'normal', 'abnormal',
                'environmental_noise', 'wav_total'}
    if not required.issubset(frame.columns):
        return None
    for col in ('normal', 'abnormal', 'environmental_noise', 'wav_total'):
        frame[col] = pd.to_numeric(frame[col], errors='coerce')
    frame = frame.dropna(subset=['normal', 'abnormal', 'environmental_noise', 'wav_total']).copy()
    return frame[frame['dataset'].eq('ToyADMOS')]

toyadmos_inventory = read_toyadmos_inventory()
if toyadmos_inventory is not None and not toyadmos_inventory.empty:
    t = toyadmos_inventory
    nt = int(t['wav_total'].sum())
    nn = int(t['normal'].sum())
    na = int(t['abnormal'].sum())
    ne = int(t['environmental_noise'].sum())
    mask_t = ds['dataset'].eq('ToyADMOS')
    ds.loc[mask_t, 'n_muestras'] = f'{nt:,} WAV inventariados (parcial: ToyCar)'.replace(',', '.')
    ds.loc[mask_t, 'desbalanceo'] = (f'ToyCar: {nn:,} normales / {na:,} anómalos; '
                                    f'{ne:,} de ruido ambiental (fuera de clases)').replace(',', '.')
    ds.loc[mask_t, 'estado_revision'] = 'ToyCar: inventario 7-Zip verificado; ToyConveyor y ToyTrain pendientes'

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

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(['🗂️ Catálogo', '📊 Muestras y desbalanceo', '📐 Variables y señales', '🔬 MIMII', '⚙️ CWRU Bearing', '🔀 MIMII-DUE / DG', '🚂 ToyADMOS / ToyADMOS2'])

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
            if name == 'MIMII':
                st.write('**Nº muestras:** 18.019 WAV por SNR (12 ZIP analizados)')
            elif name in ('MIMII-DUE', 'MIMII-DG') and dcase_inventory is not None:
                st.write(f"**Nº grabaciones inventariadas:** {record['n_muestras']}")
                st.caption('Contadas a partir de los nombres de los WAV encontrados en el análisis local.')
            elif name == 'ToyADMOS' and toyadmos_inventory is not None and not toyadmos_inventory.empty:
                st.write(f"**Nº grabaciones inventariadas:** {record['n_muestras']}")
                st.caption('ToyCar: archivos WAV identificados en el listado de 7-Zip; ToyConveyor y ToyTrain pendientes.')
            elif name == 'CWRU Bearing' and cwru_inventory is not None:
                st.write(f"**Archivos de medición:** {4 + cwru_inventory['downloaded_faults']} MAT (4 sanos y {cwru_inventory['downloaded_faults']} con fallos)")
                st.caption('Nº de ventanas / filas de entrenamiento: Pendiente de definir el segmentado de señales.')
            else:
                st.write(f"**Nº muestras:** {record['n_muestras']}")
            st.write(f"**Nº variables originales:** {record['n_variables_originales']}")
            if name == 'MIMII':
                st.write('**Desbalanceo:** 14.719 normales / 3.300 anómalas por SNR (18,31 % anómalas)')
            elif name == 'CWRU Bearing' and cwru_inventory is not None:
                st.write(f"**Recuento de archivos por clase:** 4 normales / {cwru_inventory['downloaded_faults']} con fallos")
                st.write('**Desbalanceo por muestras de entrenamiento:** Pendiente')
            else:
                st.write(f"**Desbalanceo:** {record['desbalanceo']}")
        st.write(f"**Condiciones:** {record['condiciones']}")
        st.write(f"**Estado de revisión:** {record['estado_revision']}")
        if record['fuente_url'].startswith('https://'):
            st.link_button('Abrir fuente oficial', record['fuente_url'])

with tab2:
    st.subheader('Muestras y desbalanceo')
    st.caption(
        'MIMII: recuentos de los 12 ZIP oficiales. MIMII-DUE/DG: recuentos de los WAV reconocidos '
        'en el inventario local. CWRU: inspección de archivos MAT; el resto mantiene los pendientes.'
    )

    names = filtered['dataset'].tolist()
    if not names:
        st.info('No hay datasets para los filtros seleccionados.')
    else:
        chosen = st.selectbox('Selecciona el dataset', names, key='samples_dataset')
        if chosen in ('MIMII-DUE', 'MIMII-DG') and dcase_inventory is not None and not dcase_inventory[dcase_inventory['dataset'] == chosen].empty:
            sub_dc = dcase_inventory[dcase_inventory['dataset'] == chosen].copy()
            by_label_dc = sub_dc.groupby('label')['n_files'].sum()
            total_dc = int(sub_dc['n_files'].sum())
            normal_dc = int(by_label_dc.get('normal', 0))
            anomaly_dc = int(by_label_dc.get('anomaly', 0))
            unknown_dc = total_dc - normal_dc - anomaly_dc
            pct_dc = 100 * anomaly_dc / (normal_dc + anomaly_dc) if normal_dc + anomaly_dc else 0
            q1, q2, q3, q4 = st.columns(4)
            q1.metric('WAV inventariados', f'{total_dc:,}'.replace(',', '.'))
            q2.metric('Normales', f'{normal_dc:,}'.replace(',', '.'))
            q3.metric('Anómalos', f'{anomaly_dc:,}'.replace(',', '.'))
            q4.metric('% anomalías (etiquetados)', f'{pct_dc:.2f} %'.replace('.', ','))
            st.caption('Ámbito: WAV reconocidos por analyze_dcase.py; no son ventanas de entrenamiento. '
                       'La partición train oficial incluye únicamente normales en este inventario.')
            if unknown_dc:
                st.warning(f'{unknown_dc} WAV sin etiqueta normal/anómala identificable; excluidos del porcentaje.')
            st.markdown('#### Entrenamiento y prueba')
            split_dc = sub_dc.groupby(['split', 'label'], as_index=False)['n_files'].sum()
            split_table = split_dc.pivot(index='split', columns='label', values='n_files').fillna(0).astype(int).reset_index()
            st.dataframe(split_table.rename(columns={'split':'Partición', 'normal':'Normales', 'anomaly':'Anómalos', 'sin_etiqueta':'Sin etiqueta'}), hide_index=True, use_container_width=True)
            st.markdown('#### Por tipo de máquina')
            machines_dc_table = sub_dc.pivot_table(index='machine_type', columns='label', values='n_files', aggfunc='sum', fill_value=0)
            st.bar_chart(machines_dc_table, x_label='Máquina', y_label='WAV identificados')
            st.dataframe(machines_dc_table.reset_index().rename(columns={'machine_type':'Máquina','normal':'Normales','anomaly':'Anómalos'}), hide_index=True, use_container_width=True)
            warnings_dc_path = ROOT / 'data' / 'dcase_warnings.csv'
            if warnings_dc_path.exists():
                warnings_dc = pd.read_csv(warnings_dc_path, keep_default_na=False)
                issues_dc = warnings_dc[warnings_dc['dataset'] == chosen] if 'dataset' in warnings_dc.columns else warnings_dc
                if issues_dc.empty:
                    st.success('Sin incidencias registradas al interpretar los nombres de los WAV encontrados.')
                else:
                    st.warning(f'{len(issues_dc)} incidencias en el inventario. Revisa dcase_warnings.csv.')
            st.caption('Los resultados describen los archivos encontrados, no certifican que se haya descargado la totalidad de la distribución oficial.')
        elif chosen == 'ToyADMOS' and toyadmos_inventory is not None and not toyadmos_inventory.empty:
            ti = toyadmos_inventory
            normal_t = int(ti['normal'].sum())
            abnormal_t = int(ti['abnormal'].sum())
            noise_t = int(ti['environmental_noise'].sum())
            total_t = int(ti['wav_total'].sum())
            pct_t = 100 * abnormal_t / (normal_t + abnormal_t) if normal_t + abnormal_t else 0
            x1, x2, x3, x4 = st.columns(4)
            x1.metric('WAV encontrados · ToyCar', f'{total_t:,}'.replace(',', '.'))
            x2.metric('Normales', f'{normal_t:,}'.replace(',', '.'))
            x3.metric('Anómalos', f'{abnormal_t:,}'.replace(',', '.'))
            x4.metric('% anomalías (sin ruido)', f'{pct_t:.2f} %'.replace('.', ','))
            st.info(f'Ruido ambiental auxiliar: {noise_t:,} WAV. No se incluye en el porcentaje de anomalías.'.replace(',', '.'))
            table_t = ti[['machine_type', 'normal', 'abnormal', 'environmental_noise', 'wav_total']].rename(columns={
                'machine_type': 'Máquina', 'normal': 'Normales', 'abnormal': 'Anómalos',
                'environmental_noise': 'Ruido ambiental', 'wav_total': 'Total WAV'})
            st.dataframe(table_t, hide_index=True, use_container_width=True)
            chart_t = ti[['machine_type', 'normal', 'abnormal']].set_index('machine_type')
            st.bar_chart(chart_t, x_label='Máquina', y_label='WAV identificados')
            st.caption('Inventario parcial: solo ToyCar. La distribución train/test no se ha verificado y no se infiere.')
        elif chosen != 'MIMII':
            if chosen == 'CWRU Bearing':
                cwru_path = ROOT / 'data' / 'cwru_file_analysis.csv'
                st.info('CWRU: hay un inventario oficial de 157 archivos de fallos y 4 archivos normales. La distribución por **archivos MAT** no equivale al desbalanceo de ventanas de entrenamiento.')
                if cwru_path.exists():
                    cwru_files = pd.read_csv(cwru_path, keep_default_na=False)
                    st.success(f'Análisis interno de {len(cwru_files)} archivos MAT disponible en la pestaña «CWRU · Análisis real».')
                else:
                    st.caption('Todavía no se ha importado el resultado de inspeccionar las variables internas de los MAT. La pestaña CWRU muestra el inventario de descargas.')
            else:
                st.info(
                    f'**{chosen}: análisis de archivos pendiente.** '
                    'La ficha general recoge únicamente información documental; '
                    'no mostramos recuentos parciales como si fueran estadísticas globales.'
                )
            waiting = pd.DataFrame([{
                'Dataset': chosen, 'Ámbito': 'Dataset completo', 'Unidad': 'Pendiente',
                'Total': 'Pendiente', 'Normales': 'Pendiente',
                'Anómalas': 'Pendiente', '% anomalías': 'Pendiente',
                'Origen': 'Pendiente de análisis de archivos'
            }])
            st.dataframe(waiting, hide_index=True, use_container_width=True)
        else:
            group_path = ROOT / 'data' / 'mimii_by_group.csv'
            zip_path = ROOT / 'data' / 'mimii_by_zip.csv'
            if not group_path.exists() or not zip_path.exists():
                st.warning('Faltan los resultados de MIMII en data/. Se necesitan mimii_by_group.csv y mimii_by_zip.csv.')
            else:
                mg = pd.read_csv(group_path)
                mz = pd.read_csv(zip_path)
                expected_snr = {-6, 0, 6}
                actual_snr = set(pd.to_numeric(mg['snr_db'], errors='coerce').dropna().astype(int).tolist())
                complete = len(mz) == 12 and expected_snr.issubset(actual_snr)
                warnings_path = ROOT / 'data' / 'mimii_warnings.csv'
                warnings = pd.read_csv(warnings_path) if warnings_path.exists() else None
                if not complete:
                    st.warning(f'Se han analizado {len(mz)} de los 12 ZIP previstos; los datos pueden ser parciales.')
                if warnings is None:
                    st.warning('No está disponible mimii_warnings.csv para comprobar las incidencias del análisis.')
                elif not warnings.empty:
                    st.warning(f'El análisis presenta {len(warnings)} incidencias. Revisa mimii_warnings.csv.')
                else:
                    st.caption('Inventario de ZIP sin incidencias registradas por el analizador.')

                snrs = sorted(actual_snr)
                default_snr = 0 if 0 in snrs else snrs[0]
                selected_snr = st.selectbox(
                    'Nivel de ruido (SNR)', snrs, index=snrs.index(default_snr),
                    format_func=lambda x: f'{x} dB', key='samples_snr'
                )
                st.caption(
                    'Cada nivel SNR es una versión de las mismas grabaciones. '
                    'Se muestran por separado para no triplicar el número de ejemplos.'
                )
                mm = mg[pd.to_numeric(mg['snr_db'], errors='coerce') == selected_snr].copy()
                for field in ['wav_total', 'normal', 'abnormal', 'unlabeled']:
                    mm[field] = pd.to_numeric(mm[field], errors='coerce').fillna(0).astype(int)
                normal = int(mm['normal'].sum())
                abnormal = int(mm['abnormal'].sum())
                count = int(mm['wav_total'].sum())
                unlabeled = int(mm['unlabeled'].sum())
                pct = 100 * abnormal / (normal + abnormal) if normal + abnormal else 0

                k1, k2, k3, k4 = st.columns(4)
                k1.metric('Grabaciones WAV', f'{count:,}'.replace(',', '.'))
                k2.metric('Normales', f'{normal:,}'.replace(',', '.'))
                k3.metric('Anómalas', f'{abnormal:,}'.replace(',', '.'))
                k4.metric('% anomalías', f'{pct:.2f} %'.replace('.', ','))
                if unlabeled:
                    st.warning(f'{unlabeled} WAV no tienen etiqueta identificada.')
                if complete:
                    st.success('12/12 ZIP analizados. Los recuentos mostrados corresponden solo al SNR seleccionado.')

                st.markdown('#### Comparación entre máquinas')
                machine = mm.groupby('machine_type', as_index=False)[['wav_total', 'normal', 'abnormal']].sum()
                machine['pct_abnormal'] = (100 * machine['abnormal'] / (machine['normal'] + machine['abnormal'])).round(2)
                machine_names = {'fan': 'Ventilador', 'pump': 'Bomba', 'slider': 'Deslizador', 'valve': 'Válvula'}
                machine['Máquina'] = machine['machine_type'].map(machine_names).fillna(machine['machine_type'])
                mode = st.radio('Mostrar', ['Cantidad de grabaciones', 'Distribución porcentual'],
                                horizontal=True, key='samples_chart_mode')
                long = machine.melt(id_vars=['Máquina'], value_vars=['normal','abnormal'],
                                    var_name='Clase', value_name='Grabaciones')
                long['Clase'] = long['Clase'].map({'normal': 'Normal', 'abnormal': 'Anómala'})
                chart = alt.Chart(long).mark_bar().encode(
                    y=alt.Y('Máquina:N', sort=['Ventilador','Bomba','Deslizador','Válvula'], title=None),
                    color=alt.Color('Clase:N', scale=alt.Scale(
                        domain=['Normal','Anómala'], range=['#287E72','#D18B45'])),
                    tooltip=['Máquina:N','Clase:N',alt.Tooltip('Grabaciones:Q',format=',.0f')]
                )
                if mode == 'Distribución porcentual':
                    chart = chart.encode(x=alt.X('sum(Grabaciones):Q', stack='normalize',
                                                   title='Porcentaje', axis=alt.Axis(format='%')))
                else:
                    chart = chart.encode(x=alt.X('sum(Grabaciones):Q', stack='zero',
                                                   title='Grabaciones WAV'))
                st.altair_chart(chart.properties(height=270), use_container_width=True)

                st.markdown('#### Tabla por máquina')
                display_machine = machine[['Máquina','wav_total','normal','abnormal','pct_abnormal']].rename(columns={
                    'wav_total':'Total', 'normal':'Normales', 'abnormal':'Anómalas',
                    'pct_abnormal':'% anomalías'
                })
                st.dataframe(display_machine, hide_index=True, use_container_width=True,
                    column_config={
                        'Máquina': st.column_config.TextColumn(help='Tipo de máquina grabada.'),
                        'Total': st.column_config.NumberColumn(help='Número de archivos WAV de esta máquina y SNR.'),
                        'Normales': st.column_config.NumberColumn(help='Grabaciones etiquetadas como normales.'),
                        'Anómalas': st.column_config.NumberColumn(help='Grabaciones etiquetadas como anómalas.'),
                        '% anomalías': st.column_config.NumberColumn(format='%.2f %%', help='Anómalas / (normales + anómalas) × 100.')
                    })

                with st.expander('Ver desglose por identificador (ID)'):
                    detail = mm[['machine_type', 'machine_id', 'wav_total', 'normal', 'abnormal',
                                 'pct_abnormal', 'channels', 'sample_rate_hz',
                                 'samples_per_channel', 'duration_seconds']].rename(columns={
                        'machine_type': 'Máquina', 'machine_id': 'ID', 'wav_total': 'Total',
                        'normal': 'Normales', 'abnormal': 'Anómalas', 'pct_abnormal': '% anomalías',
                        'channels': 'Canales', 'sample_rate_hz': 'Frecuencia (Hz)',
                        'samples_per_channel': 'Muestras por canal',
                        'duration_seconds': 'Duración (s)'
                    })
                    st.dataframe(detail, hide_index=True, use_container_width=True,
                        column_config={
                            'Máquina': st.column_config.TextColumn(help='Tipo de máquina industrial.'),
                            'ID': st.column_config.TextColumn(help='Identificador del modelo o unidad de máquina.'),
                            'Total': st.column_config.NumberColumn(help='WAV contabilizados dentro del ID y SNR.'),
                            'Normales': st.column_config.NumberColumn(help='WAV con etiqueta normal.'),
                            'Anómalas': st.column_config.NumberColumn(help='WAV con etiqueta anómala.'),
                            '% anomalías': st.column_config.NumberColumn(format='%.2f %%',help='Porcentaje de anomalías en ese ID.'),
                            'Canales': st.column_config.NumberColumn(help='Canales de audio del archivo inspeccionado.'),
                            'Frecuencia (Hz)': st.column_config.NumberColumn(help='Frecuencia de muestreo del archivo inspeccionado.'),
                            'Muestras por canal': st.column_config.NumberColumn(help='Puntos temporales por canal del archivo inspeccionado.'),
                            'Duración (s)': st.column_config.NumberColumn(help='Duración del archivo inspeccionado.')
                        })
                    st.download_button('Descargar desglose por ID', detail.to_csv(index=False).encode('utf-8-sig'),
                                       file_name=f'mimii_ids_{selected_snr}dB.csv', mime='text/csv')
                st.caption('Fuente: análisis local de los ZIP oficiales de MIMII mediante scripts/analyze_mimii.py. '
                           'La cantidad de grabaciones es distinta del número de muestras temporales de cada WAV.')

    st.divider()
    st.markdown('### Comparación de los 7 datasets')
    st.caption(
        'Mismas métricas, sin mezclar unidades: MIMII, MIMII-DUE y MIMII-DG muestran los WAV inventariados; '
        'CWRU muestra archivos MAT inspeccionados. Los rodamientos físicos no '
        'se cuentan como grabaciones o mediciones.'
    )
    comparison_rows = []
    mimii_summary = None
    summary_path = ROOT / 'data' / 'mimii_by_group.csv'
    if summary_path.exists():
        summary_data = pd.read_csv(summary_path)
        summary_data['snr_db'] = pd.to_numeric(summary_data['snr_db'], errors='coerce')
        available_snr = sorted(summary_data['snr_db'].dropna().unique().tolist())
        if available_snr:
            summary_snr = 0 if 0 in available_snr else available_snr[0]
            one_snr = summary_data[summary_data['snr_db'] == summary_snr]
            counted = one_snr[['wav_total', 'normal', 'abnormal', 'unlabeled']].apply(pd.to_numeric, errors='coerce').fillna(0).sum()
            mimii_summary = {
                'snr': summary_snr,
                'total': int(counted['wav_total']),
                'normal': int(counted['normal']),
                'abnormal': int(counted['abnormal']),
                'unlabeled': int(counted['unlabeled'])
            }
    for row in ds.itertuples(index=False):
        if row.dataset == 'MIMII' and mimii_summary is not None:
            n = mimii_summary['normal']
            a = mimii_summary['abnormal']
            pct = f'{100 * a / (n + a):.2f} %' if (n + a) else 'Pendiente'
            comparison_rows.append({
                'Dataset': row.dataset, 'Señal': row.tipo_senal, 'Unidad': 'Grabación WAV',
                'Total': str(mimii_summary['total']), 'Normales': str(n), 'Anómalas': str(a),
                '% anomalías': pct, 'Alcance': f'Un nivel SNR ({mimii_summary["snr"]} dB)',
                'Fuente': 'Inventario de ZIP analizados'
            })
        elif row.dataset in ('MIMII-DUE', 'MIMII-DG') and dcase_inventory is not None and not dcase_inventory[dcase_inventory['dataset'] == row.dataset].empty:
            part = dcase_inventory[dcase_inventory['dataset'] == row.dataset]
            normal_n = int(part.loc[part['label'] == 'normal', 'n_files'].sum())
            abnormal_n = int(part.loc[part['label'] == 'anomaly', 'n_files'].sum())
            unknown_n = int(part.loc[~part['label'].isin(['normal', 'anomaly']), 'n_files'].sum())
            comparison_rows.append({
                'Dataset': row.dataset, 'Señal': row.tipo_senal, 'Unidad': 'Grabación WAV',
                'Total': str(int(part['n_files'].sum())), 'Normales': str(normal_n),
                'Anómalas': str(abnormal_n),
                '% anomalías': f'{100 * abnormal_n / (normal_n + abnormal_n):.2f} %' if normal_n + abnormal_n else 'Pendiente',
                'Alcance': 'WAV inventariados (train + test)' + (f'; {unknown_n} sin etiqueta' if unknown_n else ''),
                'Fuente': 'analyze_dcase.py · nombres de WAV'
            })
        elif row.dataset == 'ToyADMOS' and toyadmos_inventory is not None and not toyadmos_inventory.empty:
            ti = toyadmos_inventory
            normal_n = int(ti['normal'].sum())
            abnormal_n = int(ti['abnormal'].sum())
            noise_n = int(ti['environmental_noise'].sum())
            total_n = int(ti['wav_total'].sum())
            comparison_rows.append({
                'Dataset': row.dataset, 'Señal': row.tipo_senal, 'Unidad': 'Grabación WAV',
                'Total': str(total_n), 'Normales': str(normal_n), 'Anómalas': str(abnormal_n),
                '% anomalías': f'{100 * abnormal_n / (normal_n + abnormal_n):.2f} %' if normal_n + abnormal_n else 'Pendiente',
                'Alcance': f'Solo ToyCar; {noise_n} WAV de ruido ambiental excluidos del porcentaje',
                'Fuente': 'Inventario 7-Zip de ToyCar.7z (rutas de WAV)'
            })
        elif row.dataset == 'CWRU Bearing' and (ROOT / 'data' / 'cwru_file_analysis.csv').exists():
            cf = pd.read_csv(ROOT / 'data' / 'cwru_file_analysis.csv', keep_default_na=False)
            if len(cf) == 161 and cf['estado_lectura'].eq('OK').all() and cf['tipo_fallo'].ne('Pendiente').all():
                n = int(cf['tipo_fallo'].eq('Normal').sum())
                a = int(cf['tipo_fallo'].ne('Normal').sum())
                comparison_rows.append({
                    'Dataset': row.dataset, 'Señal': row.tipo_senal, 'Unidad': 'Archivo MAT (no ventana)',
                    'Total': str(len(cf)), 'Normales': str(n), 'Anómalas': str(a),
                    '% anomalías': f'{100*a/(n+a):.2f} %' if n+a else 'Pendiente',
                    'Alcance': 'Archivos originales, NO desbalanceo de ventanas',
                    'Fuente': 'Inspección local de 161 archivos MAT'
                })
            else:
                comparison_rows.append({'Dataset': row.dataset, 'Señal': row.tipo_senal,
                    'Unidad': 'Pendiente', 'Total': 'Pendiente', 'Normales': 'Pendiente',
                    'Anómalas': 'Pendiente', '% anomalías': 'Pendiente',
                    'Alcance': 'Falta inspección completa', 'Fuente': 'Pendiente'})
        else:
            comparison_rows.append({
                'Dataset': row.dataset, 'Señal': row.tipo_senal, 'Unidad': 'Pendiente',
                'Total': 'Pendiente', 'Normales': 'Pendiente', 'Anómalas': 'Pendiente',
                '% anomalías': 'Pendiente', 'Alcance': 'Dataset completo: pendiente',
                'Fuente': 'Recuento global sin verificar'
            })
    compare_df = pd.DataFrame(comparison_rows)
    st.dataframe(compare_df, hide_index=True, use_container_width=True, height=290,
                 column_config={
                     'Dataset': st.column_config.TextColumn(help='Conjunto de datos que se compara.'),
                     'Señal': st.column_config.TextColumn(help='Modalidad principal de señal.'),
                     'Unidad': st.column_config.TextColumn(help='Qué cuenta como una muestra; no se mezclan rodamientos y grabaciones.'),
                     'Total': st.column_config.TextColumn(help='Total de registros de la unidad indicada.'),
                     'Normales': st.column_config.TextColumn(help='Número de registros etiquetados como normales.'),
                     'Anómalas': st.column_config.TextColumn(help='Número de registros etiquetados como anómalos.'),
                     '% anomalías': st.column_config.TextColumn(help='Anómalas / (normales + anómalas) × 100.'),
                     'Alcance': st.column_config.TextColumn(help='Condiciones o partición a las que se refieren las cifras.'),
                     'Fuente': st.column_config.TextColumn(help='Procedencia de las cifras o estado pendiente.')
                 })
    st.download_button('Descargar comparativa CSV', compare_df.to_csv(index=False).encode('utf-8-sig'),
                       file_name='ohiko_comparativa_muestras.csv', mime='text/csv')
    st.caption('Para MIMII, cada nivel de ruido incluye versiones de las mismas grabaciones. '
               'La comparativa utiliza solo un nivel (0 dB cuando está disponible), no suma los tres.')

with tab3:
    st.subheader('Señales y variables disponibles')
    st.caption('Explora qué mide realmente cada dataset y qué información proviene de archivos, rutas o documentación. '
               'No se presentan variables propuestas como si fueran columnas originales.')
    choices = filtered['dataset'].tolist()
    if not choices:
        st.info('No hay datasets para los filtros seleccionados.')
    else:
        chosen_var = st.selectbox('Selecciona el dataset', choices, key='variable_dataset')
        selected_record = ds.loc[ds['dataset'] == chosen_var].iloc[0]
        entries = variables.loc[variables['dataset'] == chosen_var].copy()
        signal_rows = entries[entries['tipo'].str.contains('Señal temporal', case=False, na=False)]
        metadata_rows = entries[entries['tipo'].str.contains('Metadato', case=False, na=False)]
        operating_rows = entries[~entries.index.isin(signal_rows.index) & ~entries.index.isin(metadata_rows.index)]

        c1, c2, c3 = st.columns(3)
        c1.metric('Modalidad', selected_record['tipo_senal'])
        c2.metric('Formato', selected_record['formato'])
        c3.metric('Unidad de análisis', selected_record['unidad_analisis'])
        st.caption('Se distinguen las señales físicas de las etiquetas y condiciones del experimento. '
                   'No son columnas originales de una tabla de entrenamiento.')

        if chosen_var == 'MIMII':
            path = ROOT / 'data' / 'mimii_by_group.csv'
            if path.exists():
                measured = pd.read_csv(path)
                for key in ['channels', 'sample_rate_hz', 'samples_per_channel', 'duration_seconds']:
                    measured[key] = pd.to_numeric(measured[key], errors='coerce')
                props = {}
                for key in ['channels', 'sample_rate_hz', 'samples_per_channel', 'duration_seconds']:
                    vals = sorted(measured[key].dropna().unique().tolist())
                    props[key] = vals
                st.markdown('#### Dimensiones técnicas comprobadas en los WAV')
                m1,m2,m3,m4 = st.columns(4)
                m1.metric('Canales', ', '.join(f'{int(x)}' for x in props['channels']) or 'Pendiente')
                m2.metric('Frecuencia', ', '.join(f'{int(x):,}'.replace(',', '.') for x in props['sample_rate_hz']) + ' Hz' if props['sample_rate_hz'] else 'Pendiente')
                m3.metric('Puntos por canal', ', '.join(f'{int(x):,}'.replace(',', '.') for x in props['samples_per_channel']) or 'Pendiente')
                m4.metric('Duración', ', '.join(f'{x:g}' for x in props['duration_seconds']) + ' s' if props['duration_seconds'] else 'Pendiente')
                st.caption('Valores leídos por el analizador de cabeceras WAV; representan propiedades de señal, no columnas tabulares independientes.')

        if chosen_var in ('MIMII-DUE', 'MIMII-DG'):
            fmt_path = ROOT / 'data' / 'dcase_audio_format.csv'
            if fmt_path.exists():
                audio_format = pd.read_csv(fmt_path, keep_default_na=False)
                audio_format = audio_format[audio_format['dataset'] == chosen_var]
                if not audio_format.empty:
                    st.markdown('#### Formato comprobado en WAV de muestra')
                    rate_vals = sorted(pd.to_numeric(audio_format['sample_rate_hz'], errors='coerce').dropna().unique())
                    channel_vals = sorted(pd.to_numeric(audio_format['channels'], errors='coerce').dropna().unique())
                    bit_vals = sorted(pd.to_numeric(audio_format['bits_per_sample'], errors='coerce').dropna().unique())
                    duration_vals = sorted(pd.to_numeric(audio_format['duration_seconds'], errors='coerce').dropna().unique())
                    f1, f2, f3, f4 = st.columns(4)
                    f1.metric('Frecuencia', ', '.join(f'{int(x):,}'.replace(',', '.') for x in rate_vals) + ' Hz')
                    f2.metric('Canales', ', '.join(str(int(x)) for x in channel_vals))
                    f3.metric('Profundidad', ', '.join(str(int(x)) for x in bit_vals) + ' bits')
                    f4.metric('Duración', ', '.join(f'{x:g}' for x in duration_vals) + ' s')
                    st.caption('Comprobación de una grabación por tipo de máquina, no de todas las cabeceras del dataset.')

        if chosen_var == 'ToyADMOS':
            st.caption('ToyCar: se han inventariado nombres y rutas de los WAV del archivo 7z. No se han leído sus cabeceras; frecuencia, canales y duración quedan pendientes.')

        st.divider()
        st.markdown('### Qué registra el dataset')
        st.caption('Señales físicas que contienen los archivos originales. Las características para entrenar modelos se extraerán después.')
        if signal_rows.empty:
            st.info('Señales: pendiente de caracterización documental.')
        else:
            signal_cards = st.columns(min(len(signal_rows), 2))
            for i, item in enumerate(signal_rows.itertuples(index=False)):
                with signal_cards[i % len(signal_cards)]:
                    with st.container(border=True):
                        st.markdown(f'#### {item.variable_o_senal}')
                        st.write(item.descripcion)
                        st.caption(f'**Origen:** {item.origen}')

        st.markdown('### Cómo se identifica cada registro')
        st.caption('Etiquetas y metadatos: permiten agrupar, filtrar o conocer si una grabación representa un fallo.')
        if metadata_rows.empty:
            st.info('Etiquetas y metadatos específicos: pendientes de verificar en el inventario.')
        else:
            metadata_cards = st.columns(min(len(metadata_rows), 3))
            for i, item in enumerate(metadata_rows.itertuples(index=False)):
                with metadata_cards[i % len(metadata_cards)]:
                    with st.container(border=True):
                        st.markdown(f'**{item.variable_o_senal}**')
                        st.write(item.descripcion)
                        st.caption(item.origen)

        st.markdown('### En qué condiciones se recogieron')
        with st.container(border=True):
            conditions = str(selected_record['condiciones']).strip()
            st.write(conditions if conditions and conditions.lower() != 'pendiente' else 'Condiciones experimentales: pendiente de verificar.')
            if not operating_rows.empty:
                st.caption('**Variables auxiliares documentadas**')
                for item in operating_rows.itertuples(index=False):
                    st.markdown(f'- **{item.variable_o_senal}:** {item.descripcion}')
            else:
                st.caption('No hay variables operativas adicionales registradas en nuestro inventario; esto no confirma que no existan.')

        with st.expander('Ver inventario técnico completo y fuentes'):
            st.caption('Aquí se conserva el desglose de las variables originales documentadas, su procedencia y el nivel de verificación.')
            if entries.empty:
                st.info('Pendiente: no hay elementos documentados para este dataset.')
            else:
                detailed = entries[['variable_o_senal', 'tipo', 'descripcion', 'origen', 'verificacion']].rename(columns={
                    'variable_o_senal': 'Elemento', 'tipo': 'Tipo', 'descripcion': 'Descripción',
                    'origen': 'Procedencia', 'verificacion': 'Comprobación'
                })
                st.dataframe(detailed, hide_index=True, use_container_width=True,
                             column_config={
                                 'Elemento': st.column_config.TextColumn(help='Nombre o señal registrada en el inventario.'),
                                 'Tipo': st.column_config.TextColumn(help='Señal temporal, metadato o variable auxiliar.'),
                                 'Descripción': st.column_config.TextColumn(help='Significado documentado.'),
                                 'Procedencia': st.column_config.TextColumn(help='Archivo o documentación que aporta este elemento.'),
                                 'Comprobación': st.column_config.TextColumn(help='Hasta dónde se ha verificado el contenido.')
                             })

        st.info('**¿Número de columnas?** En señales WAV/MAT no existe necesariamente una tabla original de filas y columnas. '
                'El número final de características del modelo dependerá de cómo segmentemos y procesemos las señales. '
                'Hasta comprobarlo, no se asigna un número artificial.')
        if not entries.empty:
            st.download_button('Descargar inventario de variables', entries.to_csv(index=False).encode('utf-8-sig'),
                               file_name=f'ohiko_variables_{chosen_var.lower().replace(" ", "_")}.csv', mime='text/csv')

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


with tab5:
    st.subheader('CWRU Bearing · Inventario de archivos originales')
    st.caption('Los datos proceden del manifiesto generado al descargar los archivos oficiales. No son resultados de entrenamiento ni recuentos de ventanas de señal.')
    st.markdown('#### ¿Qué significa cada grupo de archivos?')
    group_info = [
        ('normal', 'Rodamientos sanos, utilizados como referencia. Cuatro cargas del motor: 0, 1, 2 y 3 HP. Estos archivos se descargaron manualmente.'),
        ('drive_end_12k', '**Drive End** = rodamiento situado en el lado de accionamiento del motor; **12k** = señales registradas a 12.000 muestras por segundo (12 kHz). Contiene ensayos con fallos.'),
        ('drive_end_48k', '**Drive End** = lado de accionamiento del motor; **48k** = señales registradas a 48.000 muestras por segundo (48 kHz). Contiene ensayos con fallos.'),
        ('fan_end_12k', '**Fan End** = rodamiento situado en el lado del ventilador del motor; **12k** = señales registradas a 12.000 muestras por segundo (12 kHz). Contiene ensayos con fallos.'),
    ]
    for group_name, meaning in group_info:
        st.markdown(f'**`{group_name}/`** — {meaning}')
    with st.expander('Cómo interpretar los nombres y los fallos'):
        st.markdown('**DE**: acelerómetro en el lado de accionamiento. **FE**: acelerómetro en el lado del ventilador. **BA**: acelerómetro en la base, cuando está disponible. **RPM**: velocidad del motor, cuando consta en el archivo.')
        st.markdown('**IR**: fallo del anillo interior. **B**: fallo de una bola. **OR**: fallo del anillo exterior. Los códigos de los ensayos pueden incluir también tamaño del defecto, carga y posición respecto a la zona de carga.')
        st.caption('12k y 48k expresan frecuencia de muestreo, no el número de archivos ni de muestras de entrenamiento.')
    manifest_file = ROOT / 'data' / 'cwru_download_manifest.csv'
    if manifest_file.exists():
        cm = pd.read_csv(manifest_file, keep_default_na=False)
        successful = cm[cm['estado'].isin(['YA_EXISTIA','DESCARGADO'])].copy()
        downloaded_normals = 4  # 97.mat–100.mat, descargados manualmente y observados en capturas
        c1,c2,c3,c4 = st.columns(4)
        c1.metric('Enlaces de fallos', len(cm))
        c2.metric('Descargas de fallos registradas', len(successful))
        c3.metric('Normales (descarga manual)', downloaded_normals)
        c4.metric('Errores de descarga', len(cm)-len(successful))
        st.caption('Los 4 archivos normales (97.mat–100.mat) se registraron fuera del manifiesto; su presencia se comprobó en una captura, no mediante inspección de su contenido.')
        groups = successful.groupby('grupo').size().rename('Archivos MAT').reset_index().rename(columns={'grupo':'Grupo'})
        st.markdown('#### Archivos con fallos por grupo')
        st.caption('Se muestran archivos MAT registrados en cada grupo; sus frecuencias y posiciones se explican arriba.')
        st.bar_chart(groups.set_index('Grupo'), y='Archivos MAT', horizontal=True)
        fault_labels = successful['etiqueta'].str.extract(r'^(IR|OR|B)')[0].map({'IR':'Anillo interior','OR':'Anillo exterior','B':'Bola'}).fillna('Pendiente')
        faults = fault_labels.value_counts().rename_axis('Tipo de fallo').reset_index(name='Archivos MAT')
        st.markdown('#### Tipos de fallo documentados en los enlaces')
        st.dataframe(faults, hide_index=True, use_container_width=True)
        with st.expander('Ver inventario de enlaces y descargas'):
            st.dataframe(cm[['grupo','etiqueta','archivo','estado','bytes','url']], hide_index=True, use_container_width=True)
        st.info('Los recuentos anteriores corresponden a **archivos de medición** (4 normales y 157 con fallos), no a muestras independientes o ventanas. No utilizaremos ese porcentaje como desbalanceo del dataset de entrenamiento.')
    else:
        st.info('Falta data/cwru_download_manifest.csv. Añádelo desde los resultados del descargador.')

    detail_path = ROOT / 'data' / 'cwru_file_analysis.csv'
    if detail_path.exists():
        cf = pd.read_csv(detail_path, keep_default_na=False)
        st.markdown('#### Inspección real de variables MATLAB')
        ok = int(cf['estado_lectura'].eq('OK').sum())
        st.metric('Archivos MAT inspeccionados sin error', f'{ok} / {len(cf)}')
        st.caption('Las dimensiones siguientes proceden de las variables internas leídas con scipy.io.whosmat. Cada archivo puede contener señales de distinta longitud.')
        st.dataframe(cf[['grupo','archivo','tipo_fallo','carga_hp','n_variables_internas',
                         'canales_medidos','puntos_por_canal','variables_internas','estado_lectura']],
                     hide_index=True, use_container_width=True)
        if ok < len(cf):
            st.warning('La inspección de algunos archivos ha fallado. Consulta cwru_analysis_warnings.csv.')
        st.download_button('Descargar análisis de archivos CWRU',cf.to_csv(index=False).encode('utf-8-sig'),
                           file_name='cwru_file_analysis.csv',mime='text/csv')
    else:
        st.warning('Pendiente: inspección interna de los .mat. Ejecuta localmente scripts/analyze_cwru.py y sube cwru_file_analysis.csv a data/ en GitHub.')

with tab6:
    st.subheader('MIMII-DUE y MIMII-DG · Inventario de archivos originales')
    st.caption('Recuentos obtenidos a partir de los nombres de los WAV (sección, dominio, partición y etiqueta van en el nombre). '
               'Generados localmente con scripts/analyze_dcase.py; no se suben audios a GitHub.')
    with st.expander('¿Qué significan sección, dominio y partición?'):
        st.markdown('**Sección**: un subconjunto de cada tipo de máquina (en MIMII-DUE, aproximadamente un producto; en MIMII-DG, un tipo de cambio de condiciones).')
        st.markdown('**Dominio**: *source* es la condición habitual, con muchos ejemplos; *target* es otra condición (otra velocidad, otro ruido) con muy pocos ejemplos para entrenar.')
        st.markdown('**Partición oficial**: *train* contiene solo grabaciones normales; las anómalas aparecen únicamente en *test*.')
    dg_path = ROOT / 'data' / 'dcase_by_group.csv'
    if not dg_path.exists():
        st.info('Todavía no hay resultados. Ejecuta scripts/analyze_dcase.py en tu equipo y sube los CSV generados a la carpeta data/ del repositorio.')
    else:
        dg = pd.read_csv(dg_path, dtype={'section': str})
        datasets_dc = sorted(dg['dataset'].unique().tolist())
        chosen_dc = st.radio('Dataset', datasets_dc, horizontal=True, key='dcase_ds')
        sub = dg[dg['dataset'] == chosen_dc].copy()
        machines_dc = sorted(sub['machine_type'].unique().tolist())
        sel_m = st.multiselect('Máquinas', machines_dc, default=machines_dc, key='dcase_machines')
        sub = sub[sub['machine_type'].isin(sel_m)]
        total = int(sub['n_files'].sum())
        by_label = sub.groupby('label')['n_files'].sum()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric('WAV reconocidos', f'{total:,}')
        k2.metric('Normales', f"{int(by_label.get('normal', 0)):,}")
        k3.metric('Anómalos', f"{int(by_label.get('anomaly', 0)):,}")
        k4.metric('Máquinas', len(sel_m))
        if int(by_label.get('sin_etiqueta', 0)):
            st.warning(f"{int(by_label['sin_etiqueta']):,} WAV de evaluación no llevan etiqueta en el nombre y no se pueden usar como datos etiquetados.")
        anom_train = int(sub[(sub['split'] == 'train') & (sub['label'] == 'anomaly')]['n_files'].sum())
        if anom_train == 0:
            st.info('La partición oficial de entrenamiento no contiene anómalos. Para el test diagnóstico binario habrá que construir otra partición con los anómalos de test.')

        st.markdown('#### Reparto por máquina, partición, dominio y etiqueta')
        pivot = sub.pivot_table(index=['machine_type', 'split', 'domain'], columns='label', values='n_files',
                                aggfunc='sum', fill_value=0).reset_index()
        st.dataframe(pivot, hide_index=True, use_container_width=True)
        chart = sub.groupby(['machine_type', 'label'])['n_files'].sum().unstack(fill_value=0)
        st.bar_chart(chart, x_label='Máquina', y_label='Archivos WAV')

        with st.expander('Detalle por sección'):
            st.dataframe(sub, hide_index=True, use_container_width=True)

        fmt_path = ROOT / 'data' / 'dcase_audio_format.csv'
        if fmt_path.exists():
            fmt = pd.read_csv(fmt_path)
            st.markdown('#### Formato del audio (un WAV de muestra por máquina)')
            st.dataframe(fmt[fmt['dataset'] == chosen_dc], hide_index=True, use_container_width=True)
        warn_path = ROOT / 'data' / 'dcase_warnings.csv'
        if warn_path.exists():
            wd = pd.read_csv(warn_path)
            wd = wd[wd['dataset'] == chosen_dc]
            if wd.empty:
                st.success('Todos los WAV encontrados siguen el patrón de nombre esperado.')
            else:
                st.warning(f'{len(wd)} archivos no siguen el patrón esperado. Revisa dcase_warnings.csv.')
                st.dataframe(wd, hide_index=True, use_container_width=True)
        st.download_button('Descargar recuento MIMII-DUE / DG', sub.to_csv(index=False).encode('utf-8-sig'),
                           file_name=f'{chosen_dc.lower()}_by_group.csv', mime='text/csv')



with tab7:
    st.subheader('ToyADMOS y ToyADMOS2 · Inventario acústico')
    st.caption('Se muestran únicamente las mediciones comprobadas. ToyADMOS y ToyADMOS2 son datasets distintos y no se mezclan sus recuentos.')
    choice_toy = st.radio('Dataset', ['ToyADMOS', 'ToyADMOS2'], horizontal=True, key='toyadmos_dataset')
    if choice_toy == 'ToyADMOS':
        st.markdown('#### ToyADMOS: coches, cintas transportadoras y trenes de juguete')
        st.write('**ToyCar**: coche de juguete · **ToyConveyor**: cinta transportadora de juguete · **ToyTrain**: tren de juguete.')
        st.caption('El análisis actual corresponde al listado interno de ToyCar.7z (8 volúmenes), comprobado con 7-Zip. No se ha extraído audio.')
        if toyadmos_inventory is None or toyadmos_inventory.empty:
            st.warning('No se encuentra data/toyadmos_by_group.csv, o no tiene las columnas esperadas.')
        else:
            t = toyadmos_inventory.copy()
            normal_n = int(t['normal'].sum())
            abnormal_n = int(t['abnormal'].sum())
            noise_n = int(t['environmental_noise'].sum())
            wav_n = int(t['wav_total'].sum())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric('Total WAV inventariados', f'{wav_n:,}'.replace(',', '.'))
            c2.metric('Funcionamiento normal', f'{normal_n:,}'.replace(',', '.'))
            c3.metric('Funcionamiento anómalo', f'{abnormal_n:,}'.replace(',', '.'))
            c4.metric('Ruido ambiental', f'{noise_n:,}'.replace(',', '.'))
            if normal_n + abnormal_n:
                st.metric('Porcentaje anómalo · excluyendo ruido', f'{100 * abnormal_n / (normal_n + abnormal_n):.2f} %'.replace('.', ','))
            st.markdown('#### Clases identificadas a partir de las carpetas')
            st.markdown('**NormalSound**: funcionamiento normal · **AnomalousSound**: funcionamiento anómalo · **EnvironmentalNoise**: ruido de fondo auxiliar, fuera de la clasificación binaria.')
            class_chart = pd.DataFrame({'Categoría': ['Normal', 'Anómala', 'Ruido ambiental'],
                                        'Archivos WAV': [normal_n, abnormal_n, noise_n]}).set_index('Categoría')
            st.bar_chart(class_chart)
            display_t = t[['machine_type', 'normal', 'abnormal', 'environmental_noise', 'wav_total']].rename(columns={
                'machine_type': 'Máquina', 'normal': 'Normales', 'abnormal': 'Anómalas',
                'environmental_noise': 'Ruido ambiental', 'wav_total': 'Total WAV'})
            st.dataframe(display_t, hide_index=True, use_container_width=True)
            mismatch = t[t[['normal', 'abnormal', 'environmental_noise']].sum(axis=1) != t['wav_total']]
            if not mismatch.empty:
                st.warning('Algunas filas no cuadran: normales + anómalas + ruido ambiental ≠ total WAV. Revisa el CSV.')
            st.download_button('Descargar inventario ToyADMOS', t.to_csv(index=False).encode('utf-8-sig'),
                               file_name='toyadmos_by_group.csv', mime='text/csv')
        st.info('**Pendiente:** inventariar ToyConveyor y ToyTrain, comprobar etiquetas por caso, particiones de entrenamiento/test y dimensiones técnicas de los WAV. El porcentaje actual NO representa todo ToyADMOS.')
    else:
        st.markdown('#### ToyADMOS2 · Pendiente de análisis de datos')
        st.write('Se mantiene separado de ToyADMOS. Todavía no hemos incorporado recuentos de grabaciones de ToyADMOS2 a GitHub.')
        st.info('Cuando analicemos los archivos y metadatos de ToyADMOS2, añadiremos aquí sus estadísticas verificadas sin mezclarlas con ToyADMOS.')


st.divider()
st.caption('El catálogo combina data/datasets.csv con los inventarios analizados de data/. Los cambios enviados a GitHub se reflejan al volver a desplegar Streamlit.')

