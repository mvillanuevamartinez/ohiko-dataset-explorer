"""OHIKO — documentación pública de la familia MIMII. Página independiente."""
from pathlib import Path
from urllib.parse import quote
import hashlib
import math
import pandas as pd
import altair as alt
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title='OHIKO | MIMII', page_icon='🔊', layout='wide')
ROOT = Path(__file__).resolve().parent.parent
PAPERS = {'MIMII':'https://arxiv.org/abs/1909.09347','MIMII-DUE':'https://arxiv.org/abs/2105.02702','MIMII-DG':'https://arxiv.org/abs/2205.13879'}
DATA = {'MIMII':'https://zenodo.org/records/3384388','MIMII-DUE':'https://zenodo.org/records/4740355','MIMII-DG':'https://zenodo.org/records/6529888'}
HITACHI = 'https://www.hitachi.com/rd/about/location/crl/'
MACHINES = [
 dict(name='Ventilador', en='Fan', datasets=['MIMII','MIMII-DUE','MIMII-DG'], photo='Centrifugal_fan.jpg', author='Андреянов Денис', lic='by/3.0', desc='Genera un flujo continuo de aire o gas mediante un rotor accionado por un motor.', uses='Ventilación, refrigeración, extracción, secado y circulación de aire en procesos productivos.', parts='Motor, eje, rotor, aspas, rodamientos y carcasa.', setup='MIMII registra ventiladores en funcionamiento. DG incorpora otros sonidos de máquinas, distintas fuentes de ruido y niveles SNR.', faults='Desequilibrio, variación de tensión y obstrucción (MIMII); DG incluye también daño de aspas.', acoustic='Tonos de rotación y paso de aspas, vibración periódica y ruido aerodinámico. Un desequilibrio puede reforzar componentes periódicas.', domain='Ruido de otras máquinas, fábrica de procedencia del ruido y SNR.', chain=['Motor','Rotor y aspas','Flujo de aire']),
 dict(name='Bomba', en='Pump', datasets=['MIMII','MIMII-DUE'], photo='Warman_centrifugal_pump.jpg', author='Bernard S. Jansen', lic='by/2.5', desc='Transfiere energía al líquido para transportarlo por un circuito.', uses='Refrigeración, tratamiento de aguas, instalaciones químicas y distribución de líquidos.', parts='Motor, eje, impulsor (en bombas centrífugas), carcasa, entrada, salida y sellos.', setup='En MIMII las bombas aspiran agua de un depósito y la devuelven continuamente. DUE incluye diferentes configuraciones de bomba.', faults='Fugas, contaminación y obstrucción (MIMII).', acoustic='Fluctuaciones de caudal, turbulencia, cambios en componentes tonales o ruido de banda ancha.', domain='Condiciones de funcionamiento y ruido ambiental; no aparece en DG.', chain=['Depósito','Bomba','Retorno al depósito']),
 dict(name='Válvula', en='Valve', datasets=['MIMII','MIMII-DUE','MIMII-DG'], photo='Solenoid_valve_2019.jpg', author='ToT89', lic='by-sa/4.0', desc='Una electroválvula abre o cierra un conducto mediante un accionamiento electromagnético.', uses='Automatización, neumática, circuitos de agua y control de fluidos.', parts='Bobina, núcleo móvil, muelle, cuerpo, conductos y elementos de sellado.', setup='Se realizan ciclos repetidos de apertura y cierre. DG modifica patrones de activación, paneles y número de válvulas activas.', faults='Distintos tipos de contaminación (MIMII).', acoustic='Impulsos breves durante apertura y cierre; los promedios de todo el clip pueden ocultar eventos cortos.', domain='Patrón de apertura/cierre, paneles y número de válvulas activas.', chain=['Señal eléctrica','Bobina y émbolo','Paso del fluido']),
 dict(name='Guía lineal', en='Slider / Slide rail', datasets=['MIMII','MIMII-DUE','MIMII-DG'], photo='Attuatore_lineare_su_motore_passo_passo.JPG', author='Frgras', lic='by-sa/3.0', desc='Desplaza una plataforma de forma controlada a lo largo de una trayectoria recta.', uses='Robótica, CNC, posicionamiento, líneas de montaje y equipos automatizados.', parts='Carril, plataforma móvil, motor, transmisión por correa o husillo y lubricación.', setup='Se registran desplazamientos repetitivos a distintas velocidades. DG modifica también la aceleración y el ruido ambiental.', faults='Daño del carril, correa floja y ausencia de grasa (MIMII).', acoustic='Ruido de fricción, impactos localizados y variaciones durante la aceleración o inversión del movimiento.', domain='Velocidad, aceleración y ruido de otra fábrica.', chain=['Motor','Transmisión','Plataforma sobre carril']),
 dict(name='Caja de engranajes', en='Gearbox', datasets=['MIMII-DUE','MIMII-DG'], photo='Engine_and_Gearbox_cutaway-001.jpg', author='NJR ZA', lic='by-sa/3.0', desc='Transmite movimiento y modifica la relación entre velocidad y par mediante engranajes.', uses='Accionamientos industriales, robots, transportadores y elevación de cargas.', parts='Engranajes, ejes, rodamientos, carcasa y lubricación.', setup='El montaje descrito emplea un motor DC y un mecanismo de biela-manivela para transformar rotación en desplazamiento de una carga.', faults='Daño en engranajes y alteraciones de tensión descritas en el estudio DG.', acoustic='Frecuencia de engrane, armónicos, bandas laterales e impactos por defectos mecánicos.', domain='Tensión, masa de la carga y unidad de engranajes.', chain=['Motor DC','Engranajes','Biela-manivela y carga']),
 dict(name='Rodamiento', en='Bearing', datasets=['MIMII-DG'], photo='Ball_bearing.jpg', author='Solaris2006', lic='by-sa/3.0', desc='Sostiene un eje giratorio y reduce el rozamiento entre piezas.', uses='Motores, turbinas, bombas, ventiladores y equipos rotativos.', parts='Anillo interior, anillo exterior, elementos rodantes, jaula y lubricación.', setup='DG estudia un conjunto de rodamientos de bolas sobre un eje accionado por un motor de husillo.', faults='Excentricidad del rodamiento en dos direcciones; no asumir los defectos IR/OR/B de CWRU.', acoustic='Impulsos y componentes periódicas asociadas a la rotación; dependen de velocidad y geometría.', domain='Velocidad de rotación, posición del micrófono y ruido de otra fábrica.', chain=['Motor y eje','Rodamiento','Giro con menor fricción']),
]

def photo(m):
    name=m['photo']; h=hashlib.md5(name.encode()).hexdigest()
    url=f'https://upload.wikimedia.org/wikipedia/commons/{h[0]}/{h[:2]}/{quote(name)}'
    source='https://commons.wikimedia.org/wiki/File:'+quote(name)
    license_url='https://creativecommons.org/licenses/'+m['lic']+'/'
    st.markdown(f'<img src="{url}" alt="Ejemplo representativo de {m["name"]}" style="width:100%;height:230px;object-fit:contain;background:#f4f6f8;border-radius:8px;" loading="lazy">', unsafe_allow_html=True)
    st.caption(f'Imagen representativa · {m["author"]} · [Ficha y créditos]({source}) · [CC {m["lic"].upper()}]({license_url}). No corresponde necesariamente al equipo de Hitachi.')

def flow(labels):
    cols=st.columns(len(labels))
    for i,(c,label) in enumerate(zip(cols,labels)):
        c.markdown(f'<div style="border:1px solid #8da6b6;border-radius:9px;padding:15px 8px;text-align:center;min-height:62px;background:rgba(40,126,114,.07)"><b>{label}</b>{" →" if i<len(labels)-1 else ""}</div>',unsafe_allow_html=True)

def cite(names):
    st.caption('Fuentes: '+' · '.join(f'[{n}]({PAPERS[n]})' for n in names))

def fmt(n): return f'{int(n):,}'.replace(',','.')

st.title('MIMII · Contexto industrial')
st.caption('OHIKO Dataset Explorer / origen, maquinaria física, adquisición de datos y documentación científica')
a,b,c,d=st.columns(4)
a.metric('Datasets','3'); b.metric('Tipos de máquina','6'); c.metric('Publicaciones','2019–2022'); d.metric('Origen institucional','Japón')
st.markdown('**MIMII** significa *Malfunctioning Industrial Machine Investigation and Inspection*. Es una familia de conjuntos de grabaciones de maquinaria para estudiar la detección acústica de anomalías (ASD), no un único fichero ni tres particiones de un mismo dataset.')
st.info('Los sonidos de maquinaria proceden de equipos físicos. Se recrean condiciones de fallo y se mezclan grabaciones de ruido industrial real. No se debe interpretar el conjunto como un historial de averías espontáneas en fábricas identificadas.')
tabs=st.tabs(['Origen e historia','Maquinaria','Adquisición de audio','Datos y dominios','Aplicación en OHIKO','Fuentes'])
with tabs[0]:
    st.header('Origen y evolución')
    cols=st.columns(3)
    for col,(year,name,desc) in zip(cols,[(2019,'MIMII','Detección de anomalías bajo ruido industrial.'),(2021,'MIMII-DUE','Robustez ante cambios operativos y ambientales; adaptación de dominio.'),(2022,'MIMII-DG','Generalización cuando el cambio de dominio puede no ser detectable.')]):
        with col:
            with st.container(border=True):
                st.subheader(str(year)); st.markdown(f'**{name}**'); st.write(desc); st.markdown(f'[Artículo]({PAPERS[name]}) · [Dataset]({DATA[name]})')
    st.header('Hitachi, Ltd. — Research and Development Group')
    left,right=st.columns([1,1.3])
    with left:
        st.write('Multinacional japonesa de ingeniería y tecnología. Las tres publicaciones identifican al grupo de I+D de Hitachi como afiliación de sus autores.')
        st.markdown('**Dirección institucional:** 1-280 Higashi-koigakubo, Kokubunji, Tokio 185-8601, Japón.')
        st.markdown(f'[Centro de investigación de Hitachi]({HITACHI})')
        st.warning('Esta dirección es la afiliación institucional, no una localización de grabación confirmada. Las fábricas que aportaron ruido no están identificadas públicamente en los artículos.')
    with right:
        q=quote('Hitachi Central Research Laboratory, Kokubunji, Tokyo, Japan')
        components.iframe(f'https://maps.google.com/maps?q={q}&z=14&output=embed',height=350,scrolling=False)
        st.markdown(f'[Abrir ubicación en Google Maps](https://www.google.com/maps/search/?api=1&query={q})')
    with st.expander('Investigadores y publicaciones'):
        st.write('**2019:** Harsh Purohit, Ryo Tanabe, Kenji Ichige, Takashi Endo, Yuki Nikaido, Kaori Suefusa, Yohei Kawaguchi.')
        st.write('**2021:** Ryo Tanabe, Harsh Purohit, Kota Dohi, Takashi Endo, Yuki Nikaido, Toshiki Nakamura, Yohei Kawaguchi.')
        st.write('**2022:** Kota Dohi, Tomoya Nishida, Harsh Purohit, Ryo Tanabe, Takashi Endo, Masaaki Yamamoto, Yuki Nikaido, Yohei Kawaguchi.')
    st.header('¿Por qué se desarrollaron?')
    st.write('La inspección acústica permite vigilar equipos sin contacto directo con sus componentes. La detección temprana de sonidos anómalos puede apoyar el mantenimiento basado en condición, reducir paradas e identificar equipos que necesitan inspección.')
    flow(['Máquina en operación','Micrófono','Procesamiento de señal','Modelo ASD','Normal / Alerta'])
    st.caption('Esquema conceptual; una alerta no equivale por sí misma a un diagnóstico de la pieza dañada.')
    cite(PAPERS)
with tabs[1]:
    st.header('Seis tipos de maquinaria industrial')
    presence=pd.DataFrame([{'Máquina':m['name'],**{n:'Sí' if n in m['datasets'] else '—' for n in PAPERS}} for m in MACHINES])
    st.dataframe(presence,hide_index=True,use_container_width=True)
    st.caption('Ventilador, válvula y guía lineal aparecen en las tres familias; la coincidencia del tipo no garantiza que sean las mismas unidades físicas.')
    for start in range(0,6,3):
        for col,m in zip(st.columns(3),MACHINES[start:start+3]):
            with col:
                with st.container(border=True):
                    st.markdown(f'### {m["name"]}'); photo(m); st.write(m['desc'])
    st.divider(); st.header('Ficha técnica de cada máquina')
    mode=st.radio('Visualización',['Todas las máquinas','Seleccionar una máquina'],horizontal=True)
    selected=MACHINES
    if mode=='Seleccionar una máquina':
        choice=st.selectbox('Máquina',[x['name'] for x in MACHINES],key='mimii_detail_machine')
        selected=[m for m in MACHINES if m['name']==choice]
    for m in selected:
        st.subheader(f'{m["name"]} · {m["en"]}')
        l,r=st.columns([1,2])
        with l: photo(m)
        with r:
            st.markdown(f'**Qué es:** {m["desc"]}')
            st.markdown(f'**Aplicaciones industriales habituales:** {m["uses"]}')
            st.markdown(f'**Componentes habituales:** {m["parts"]}')
            flow(m['chain'])
        st.markdown(f'**Montaje o funcionamiento registrado:** {m["setup"]}')
        st.markdown(f'**Ejemplos de fallos documentados:** {m["faults"]}')
        st.markdown(f'**Efectos acústicos esperables (interpretación física):** {m["acoustic"]}')
        st.markdown(f'**Condiciones de dominio:** {m["domain"]}')
        cite(m['datasets']); st.divider()
with tabs[2]:
    st.header('Cómo se obtuvieron las grabaciones')
    flow(['Máquina física','Grabación acústica','Mezcla con ruido real','WAV de 10 s'])
    st.write('Los investigadores registran el funcionamiento normal y anómalo de equipos físicos. El ruido ambiental se registra por separado en fábricas reales y se combina posteriormente con los sonidos de las máquinas.')
    st.markdown('#### Instrumentación')
    a,b,c=st.columns(3); a.metric('Frecuencia','16 kHz'); b.metric('Duración','10 s'); c.metric('Puntos por canal','160.000')
    st.write('En MIMII se utiliza un array circular TAMAGO-03 de System In Frontier, de ocho micrófonos, con diámetro de 68 mm y separación angular de 45°. DUE publica el primer canal; DG también ofrece audio monocanal.')
    dots=''.join(f'<circle cx="{180+70*math.cos(i*math.pi/4):.1f}" cy="{105-70*math.sin(i*math.pi/4):.1f}" r="7" fill="#287e72"/><text x="{180+88*math.cos(i*math.pi/4):.1f}" y="{109-88*math.sin(i*math.pi/4):.1f}" text-anchor="middle" font-size="12" fill="#334155">{i+1}</text>' for i in range(8))
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 220" width="360" height="220"><rect width="360" height="220" rx="10" fill="#f1f5f9"/><circle cx="180" cy="105" r="70" fill="none" stroke="#94a3b8" stroke-width="2"/><path d="M110 105H250" stroke="#64748b" stroke-dasharray="5 4"/>{dots}<text x="180" y="98" text-anchor="middle" font-size="13" fill="#334155">68 mm</text><text x="180" y="210" text-anchor="middle" font-size="12" fill="#334155">Array circular · 8 elementos</text></svg>'
    l,r=st.columns(2)
    with l: st.image(svg,caption='Esquema propio a partir de Purohit et al. (2019), figura 1.')
    with r:
        st.dataframe(pd.DataFrame({'Máquina':['Ventilador','Bomba','Válvula','Guía lineal','Engranajes'],'MIMII (cm)':[50,50,10,50,'—'],'DUE (cm)':[60,'60–100',60,60,60]}).astype(str),hide_index=True,use_container_width=True)
        st.caption('Distancias entre equipo y micrófono; no representa máquinas grabadas simultáneamente.')
    st.markdown('#### Entornos experimentales')
    st.dataframe(pd.DataFrame([['Ventilador','Reverberante','Cabina acústica','Sala insonorizada'],['Bomba','Reverberante','Sala convencional','—'],['Válvula','Reverberante','Sala convencional','Sala insonorizada'],['Guía lineal','Reverberante','Cámara anecoica','Cámara anecoica'],['Engranajes','—','Cámara anecoica','Cámara anecoica'],['Rodamiento','—','—','Cámara anecoica']],columns=['Máquina','MIMII','DUE','DG']),hide_index=True,use_container_width=True)
    st.write('Una cámara anecoica reduce las reflexiones del sonido. En DUE se añadió reverberación simulada (RT60 de 0,3 s) a los sonidos de engranajes y guías lineales grabados en cámara anecoica.')
    st.markdown('#### Explorar la relación señal-ruido (SNR)')
    snr=st.select_slider('SNR de MIMII (dB)',options=[-6,0,6],value=0)
    power=pd.DataFrame({'Componente':['Máquina (referencia)','Ruido'],'Potencia relativa':[1,10**(-snr/10)]})
    st.altair_chart(alt.Chart(power).mark_bar().encode(x=alt.X('Potencia relativa:Q',title='Potencia relativa'),y=alt.Y('Componente:N',title=None),color=alt.Color('Componente:N',scale=alt.Scale(range=['#287e72','#d18b45']),legend=None),tooltip=['Componente','Potencia relativa']).properties(height=120),use_container_width=True)
    st.caption('Ejemplo teórico: la potencia de referencia de la máquina es 1. No es una medición de un WAV concreto.')
    st.warning('Los tres SNR del MIMII original reutilizan las mismas grabaciones base: no deben repartirse aleatoriamente entre entrenamiento y prueba como si fueran independientes.')
    st.markdown('#### Procedencia geográfica del ruido')
    st.write('Los artículos indican ruido registrado en varias fábricas reales; DG diferencia fuentes A, B y C. No publican nombres ni coordenadas de las fábricas. Tampoco se ha establecido el fabricante o modelo comercial de todas las unidades ensayadas.')
    cite(PAPERS)
with tabs[3]:
    st.header('Características y datos disponibles')
    st.dataframe(pd.DataFrame([['MIMII',2019,4,8,'IDs 00, 02, 04, 06 en versión pública','−6 / 0 / +6 dB'],['MIMII-DUE',2021,5,1,'6 secciones por tipo','Source / target'],['MIMII-DG',2022,5,1,'3 secciones por tipo','Source / target']],columns=['Dataset','Año','Tipos','Canales','Organización','Condición']),hide_index=True,use_container_width=True)
    st.markdown('#### Inventario local del MIMII original')
    base=pd.DataFrame({'Máquina':['Ventilador','Bomba','Guía lineal','Válvula'],'Normal':[4075,3749,3204,3691],'Anómala':[1475,456,890,479]})
    path=ROOT/'data'/'mimii_by_group.csv'
    origin='Referencia de inventario facilitada: 18.019 WAV por SNR.'
    if path.exists():
        try:
            raw=pd.read_csv(path); sub=raw[pd.to_numeric(raw['snr_db'],errors='coerce')==0].copy()
            if not sub.empty:
                for field in ['normal','abnormal']: sub[field]=pd.to_numeric(sub[field],errors='raise')
                base=sub.groupby('machine_type',as_index=False)[['normal','abnormal']].sum().rename(columns={'machine_type':'Máquina','normal':'Normal','abnormal':'Anómala'})
                base['Máquina']=base['Máquina'].map({'fan':'Ventilador','pump':'Bomba','slider':'Guía lineal','valve':'Válvula'}).fillna(base['Máquina']); origin='CSV local mimii_by_group.csv, SNR 0 dB; alcance según inventario.'
        except (ValueError,KeyError,OSError) as exc: st.warning(f'No se pudo leer el inventario; se muestra la referencia: {exc}')
    n=int(base.Normal.sum()); a=int(base['Anómala'].sum()); c1,c2,c3=st.columns(3); c1.metric('WAV etiquetados',fmt(n+a)); c2.metric('Normales',fmt(n)); c3.metric('Anómalos',fmt(a))
    long=base.melt('Máquina',var_name='Clase',value_name='WAV'); percent=st.checkbox('Mostrar distribución porcentual',key='mimii_pct')
    st.altair_chart(alt.Chart(long).mark_bar().encode(y=alt.Y('Máquina:N',title=None),x=alt.X('sum(WAV):Q',stack='normalize' if percent else 'zero',axis=alt.Axis(format='%' if percent else ',d'),title='Proporción' if percent else 'Grabaciones'),color=alt.Color('Clase:N',scale=alt.Scale(domain=['Normal','Anómala'],range=['#287e72','#d18b45'])),tooltip=['Máquina','Clase','WAV']).properties(height=250),use_container_width=True)
    base['% anomalías']=(100*base['Anómala']/(base.Normal+base['Anómala'])).round(2); st.dataframe(base,hide_index=True,use_container_width=True); st.caption(origin)
    st.markdown('#### Inventarios DUE y DG')
    p=ROOT/'data'/'dcase_by_group.csv'
    if p.exists():
        try:
            dc=pd.read_csv(p); dc=dc[dc.dataset.isin(['MIMII-DUE','MIMII-DG'])].copy(); dc['n_files']=pd.to_numeric(dc['n_files'],errors='raise')
            if not dc.empty:
                st.dataframe(dc.groupby(['dataset','label'],as_index=False).n_files.sum().pivot(index='dataset',columns='label',values='n_files').fillna(0),use_container_width=True); st.caption('Recuentos de WAV inventariados en el repositorio, no necesariamente de todas las versiones oficiales.')
        except (ValueError,KeyError,OSError) as exc: st.warning(f'Inventario DCASE no disponible: {exc}')
    else: st.info('No se encuentra dcase_by_group.csv; no se asignan recuentos locales ficticios.')
    st.header('Cambio de dominio')
    st.write('Un dominio representa las condiciones en las que se registra la señal. Un equipo sano puede sonar distinto si cambia su velocidad, carga o ruido ambiental. El reto es no confundir ese cambio con una avería.')
    flow(['Source: condición conocida','Cambio operativo o ambiental','Target: condición distinta'])
    st.dataframe(pd.DataFrame([['DUE','1.000 o más','3','Solo normales'],['DG','990','10','Solo normales']],columns=['Dataset','Train source por sección','Train target por sección','Etiquetas train']),hide_index=True,use_container_width=True)
    st.caption('En DG, el artículo especifica 50 normales y 50 anómalos de cada dominio en test por sección (200 en total).')
    dg=pd.DataFrame([['Ventilador','Otros sonidos de máquinas','Ruido de otra fábrica','SNR'],['Engranajes','Voltaje','Masa de la carga','Unidad de engranajes'],['Rodamiento','Velocidad de rotación','Posición del micrófono','Ruido de otra fábrica'],['Guía lineal','Velocidad','Aceleración','Ruido de otra fábrica'],['Válvula','Patrón de activación','Paneles circundantes','Número de válvulas activas']],columns=['Máquina','Sección 00','Sección 01','Sección 02'])
    st.markdown('#### Escenarios de MIMII-DG'); st.dataframe(dg,hide_index=True,use_container_width=True)
    st.markdown('#### Rangos físicos de los experimentos DG')
    st.dataframe(pd.DataFrame([['Rodamiento','Velocidad de rotación','2.000–26.000 rpm'],['Guía lineal','Velocidad','100–1.300 mm/s'],['Guía lineal','Aceleración','0,01–0,14 m/s²'],['Engranajes','Tensión','0,6–3,5 V'],['Engranajes','Masa','0–250 g'],['Ventilador','SNR, sección 02','−15 a +3 dB']],columns=['Máquina','Parámetro','Rango documentado']),hide_index=True,use_container_width=True)
    st.caption('Rangos que engloban los valores discretos de source y target de la tabla 1 del artículo DG; no son intervalos continuos de muestreo.')
    st.write('DUE documenta más de 42.000 clips en el conjunto descrito en su artículo. Cada sección corresponde aproximadamente a un producto; fan 01 incluye dos del mismo fabricante. El inventario local puede abarcar solo parte de la publicación.')
    cite(['MIMII-DUE','MIMII-DG'])
with tabs[4]:
    st.header('Interés para OHIKO')
    st.write('La familia MIMII permite comparar la detección de anomalías acústicas bajo distintos niveles de ruido, condiciones de operación y escasez de muestras target. La existencia de estos retos no implica que QML sea superior a ML clásico.')
    flow(['WAV','Extracción de características','Tabla de muestras','ML clásico / QML','Evaluación'])
    st.dataframe(pd.DataFrame([['RMS / energía','Intensidad de la señal'],['Pico / factor de cresta','Eventos impulsivos'],['Energía por bandas','Distribución espectral'],['MFCC','Forma de la envolvente espectral']],columns=['Característica propuesta','Interpretación']),hide_index=True,use_container_width=True)
    st.markdown('#### Controles de validez experimental')
    st.markdown('''- Mantener juntas las versiones SNR y ventanas de una misma grabación al crear splits.\n- Separar source y target cuando se mida transferencia; no ajustar hiperparámetros con el test target.\n- Si se construye una evaluación supervisada, documentar la nueva partición y conservar un test independiente.\n- Comparar contra modelos clásicos fuertes y reportar AUROC y AUPRC junto con la prevalencia.\n- Comprobar si el modelo identifica la condición operativa en lugar del fallo.\n- No confundir grabaciones, canales, ventanas y unidades físicas.''')
    st.info('Las anomalías experimentales son útiles para benchmarking, pero no garantizan la representatividad de todas las averías industriales reales.')
with tabs[5]:
    st.header('Documentación y fuentes públicas')
    for name in PAPERS:
        with st.container(border=True):
            st.subheader(name); st.markdown(f'[Publicación científica]({PAPERS[name]}) · [Descarga y licencia en Zenodo]({DATA[name]})')
    st.markdown(f'[Hitachi — Central Research Laboratory]({HITACHI}) · [MIMII baseline](https://github.com/MIMII-hitachi/mimii_baseline) · [DCASE 2021 Task 2](https://dcase.community/challenge2021/task-unsupervised-detection-of-anomalous-sounds)')
    st.warning('Revisar las licencias de cada edición en Zenodo antes de reutilizar audios o derivados, especialmente las restricciones no comerciales de DUE/DG y las condiciones de atribución. Esta página no distribuye audio ni documentación interna.')
    st.markdown('**Trazabilidad:** los montajes, ejemplos de fallos y escenarios se basan en los artículos; las aplicaciones, componentes habituales y consecuencias acústicas son explicaciones técnicas generales. Las fotografías proceden de Wikimedia Commons y son ilustrativas. Los gráficos de inventario usan CSV locales si están disponibles; el gráfico SNR es teórico.')
st.divider(); st.caption('OHIKO · MIMII | Documentación de contexto industrial. Sin archivos de audio ni datos privados.')
