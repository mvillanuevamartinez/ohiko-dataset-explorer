"""OHIKO — documentación pública de la familia MIMII. Página independiente."""
from pathlib import Path
from urllib.parse import quote
import hashlib
import math
import pandas as pd
import altair as alt
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title='OHIKO | MIMII Contexto Industrial', page_icon='🔊', layout='wide')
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


# Galerías: la fotografía original se conserva y los dibujos técnicos son propios.
# Los esquemas son conceptuales, no planos ni imágenes de las unidades ensayadas.
from html import escape

GALLERY = {
    'Ventilador': [
        ('Rotor y aspas', 'El motor hace girar el eje y las aspas impulsan el aire.', 'fan'),
        ('Motor, eje y rodamientos', 'Los rodamientos sostienen el eje y permiten su giro.', 'shaft'),
    ],
    'Bomba': [
        ('Impulsor y carcasa', 'El impulsor transfiere energía al líquido; la carcasa lo conduce a la salida.', 'pump'),
        ('Circuito de recirculación', 'El agua sale del depósito, atraviesa la bomba y vuelve al depósito.', 'loop'),
    ],
    'Válvula': [
        ('Corte de una electroválvula', 'La bobina acciona el émbolo y regula el paso del fluido.', 'valve'),
        ('Apertura y cierre', 'El movimiento del émbolo produce eventos acústicos breves.', 'valve_cycle'),
    ],
    'Guía lineal': [
        ('Carril y plataforma móvil', 'El carro se desplaza sobre las guías; el accionamiento controla su posición.', 'slider'),
        ('Transmisión por correa', 'Una correa y dos poleas convierten el giro del motor en desplazamiento del carro.', 'belt'),
    ],
    'Caja de engranajes': [
        ('Engranajes y ejes', 'Los dientes transmiten el movimiento entre los ejes.', 'gears'),
        ('Mecanismo biela-manivela', 'El giro se transforma en un movimiento alternativo de la carga.', 'crank'),
    ],
    'Rodamiento': [
        ('Anillos, bolas y jaula', 'Las bolas ruedan entre los dos anillos; la jaula las mantiene separadas.', 'bearing'),
        ('Rodamientos sobre un eje', 'Dos apoyos sostienen el eje accionado por el motor.', 'shaft'),
    ],
}

def part_diagram(kind, title):
    # SVG estático, sin dependencias externas. Paleta y leyendas propias.
    steel='#64748b'; blue='#287e72'; orange='#d18b45'; ink='#23374a'
    def rect(x,y,w,h,fill='#dce5eb',stroke=steel,r=5):
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
    def circle(x,y,r,fill='#dce5eb',stroke=steel):
        return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
    def line(x,y,x2,y2,color=steel,w=3,arrow=False):
        return f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" '+('marker-end="url(#arrow)"' if arrow else '')+'/>'
    def text(x,y,t,size=13,anchor='middle'):
        return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial,sans-serif" font-size="{size}" fill="{ink}">{escape(t)}</text>'
    def label(x,y,t,tx,ty):
        return line(x,y+5,tx,ty,steel,1)+text(x,y,t)
    def gear(x,y,r):
        g=circle(x,y,r-5,'#c7d7e0')
        for i in range(12):
            g+=f'<rect x="{x-4}" y="{y-r-3}" width="8" height="12" rx="1" fill="{steel}" transform="rotate({i*30} {x} {y})"/>'
        return g+circle(x,y,10,'#f8fafc')
    out=''
    if kind=='fan':
        out=circle(250,148,88,'#e5edf1')+circle(250,148,72,'#f8fafc')
        for i in range(6):
            out+=f'<path d="M250 148 Q208 103 240 80 Q278 91 250 148" fill="{blue}" stroke="{steel}" transform="rotate({i*60} 250 148)"/>'
        out+=circle(250,148,17,orange)+label(92,75,'Carcasa',174,99)+label(398,95,'Aspas',284,110)+label(390,218,'Rotor / cubo',264,157)
    elif kind=='shaft':
        out=rect(43,110,98,80)+rect(55,123,74,53,'#a8c6ce')+rect(140,142,310,16,steel)+rect(210,119,38,62)+rect(350,119,38,62)
        for x in [220,238,360,378]:
            out+=circle(x,131,5,orange)+circle(x,169,5,orange)
        out+=label(91,83,'Motor',91,110)+label(300,85,'Eje',300,142)+label(228,225,'Rodamiento 1',229,181)+label(370,225,'Rodamiento 2',370,181)
    elif kind=='pump':
        out=circle(255,154,83,'#dce5eb')+circle(255,154,65,'#f8fafc')+rect(48,137,125,34,'#b4dce4')+rect(280,64,140,30,'#b4dce4')+rect(280,64,32,55,'#b4dce4')
        for i in range(6):
            out+=f'<path d="M255 154 Q292 140 278 101" fill="none" stroke="{blue}" stroke-width="9" stroke-linecap="round" transform="rotate({i*60} 255 154)"/>'
        out+=circle(255,154,13,orange)+line(60,154,158,154,blue,3,True)+line(319,79,406,79,blue,3,True)+text(100,125,'Entrada')+text(386,55,'Salida')+label(400,200,'Carcasa',332,174)+label(140,243,'Impulsor',231,185)
    elif kind=='loop':
        out=rect(55,145,150,100,'#e5edf1')+rect(65,180,130,55,'#b4dce4')+circle(365,143,45,'#dce5eb')+f'<path d="M95 205 V90 H365 V98 M365 188 V216 H205" fill="none" stroke="{blue}" stroke-width="9" stroke-linejoin="round"/>'+line(140,90,210,90,blue,3,True)+line(320,216,240,216,blue,3,True)+text(130,212,'Agua')+text(365,148,'Bomba')+text(130,267,'Depósito')+text(250,73,'Aspiración')+text(287,245,'Retorno')
    elif kind in ('valve','valve_cycle'):
        centers=[250] if kind=='valve' else [130,370]
        for j,x in enumerate(centers):
            opened=kind=='valve' or j==0
            out+=rect(x-78,163,156,42,'#b4dce4')+rect(x-38,68,76,83,'#dce5eb')+rect(x-25,78,50,59,'#f8fafc')
            for yy in range(85,134,9):
                out+=rect(x-35,yy,12,5,orange,orange,1)+rect(x+23,yy,12,5,orange,orange,1)
            out+=rect(x-9,110 if opened else 133,18,53,steel)+line(x-65,184,x+65 if opened else x-16,184,blue,3,True)
            if not opened: out+=rect(x-9,176,18,27,steel)
            if kind=='valve_cycle': out+=text(x,236,'Abierta' if opened else 'Cerrada',15)
        if kind=='valve': out+=label(105,92,'Bobina',214,100)+label(393,118,'Émbolo',259,140)+label(375,232,'Conducto',310,195)+text(115,185,'Fluido')
    elif kind in ('slider','belt'):
        out=rect(50,173,400,15,steel)+rect(50,210,400,15,steel)+rect(184,130,130,105,'#c7d7e0')+rect(198,146,102,72,'#f8fafc')+line(185,100,315,100,blue,3,True)+line(315,112,185,112,blue,3,True)
        if kind=='belt':
            out+=circle(78,198,23,orange)+circle(422,198,23,orange)+line(78,175,422,175,orange,4)+line(78,221,422,221,orange,4)+label(91,153,'Polea',78,177)+label(412,252,'Correa',380,221)
        else: out+=label(88,250,'Guías',115,217)+label(365,250,'Carro',300,224)
        out+=text(250,80,'Desplazamiento lineal')+text(250,190,'Plataforma')
    elif kind=='gears':
        out=rect(57,62,386,175,'#e5edf1')+line(35,150,465,150,steel,10)+gear(182,150,55)+gear(294,150,68)+label(135,45,'Engranaje 1',172,95)+label(350,45,'Engranaje 2',319,88)+text(88,258,'Entrada')+text(410,258,'Salida')
    elif kind=='crank':
        out=rect(30,112,85,62)+text(72,147,'Motor DC')+line(115,143,167,143,steel,8)+gear(184,143,33)+circle(260,143,45,'#e5edf1')+line(184,143,215,143,steel,5)+circle(285,117,6,orange)+line(285,117,405,147,steel,8)+rect(382,131,66,34,'#c7d7e0')+line(360,181,470,181,steel,4)+line(370,96,450,96,blue,3,True)+label(240,230,'Manivela',260,185)+label(344,73,'Biela',345,131)+text(415,205,'Carga')
    elif kind=='bearing':
        out=circle(250,148,96,'#a8bbc7')+circle(250,148,78,'#f8fafc')+circle(250,148,62,'#d18b45')+circle(250,148,52,'#f8fafc')+circle(250,148,43,'#a8bbc7')+circle(250,148,28,'#f8fafc')
        for i in range(10):
            a=i*math.tau/10; out+=circle(250+65*math.cos(a),148+65*math.sin(a),11,'#dce5eb')
        out+=label(90,65,'Anillo exterior',181,87)+label(408,77,'Bolas',300,106)+label(407,225,'Jaula',301,186)+label(95,244,'Anillo interior',218,176)
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="500" height="285" viewBox="0 0 500 285"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" fill="{blue}"/></marker></defs><rect width="500" height="285" rx="10" fill="#f4f6f8"/>{out}</svg>'

def gallery(m, scope):
    slides=GALLERY[m['name']]
    key=f'mimii_gallery_{scope}_{m["en"]}'
    if key not in st.session_state: st.session_state[key]=0
    total=len(slides)+1
    def move(step):
        st.session_state[key]=(st.session_state[key]+step)%total
    idx=st.session_state[key]
    if idx==0:
        photo(m)
    else:
        title,description,kind=slides[idx-1]
        st.markdown(f'**{title}**')
        st.image(part_diagram(kind,title),use_container_width=True)
        st.caption(description+' · Esquema técnico propio, ilustrativo.')
    prev,mid,nxt=st.columns([1,2,1])
    prev.button('◀',key=key+'_prev',on_click=move,args=(-1,),help='Imagen anterior',use_container_width=True)
    mid.markdown(f'<div style="text-align:center;padding:8px 0">{idx+1} / {total}</div>',unsafe_allow_html=True)
    nxt.button('▶',key=key+'_next',on_click=move,args=(1,),help='Imagen siguiente',use_container_width=True)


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
st.markdown("""
**MIMII** significa *Malfunctioning Industrial Machine Investigation and Inspection* (investigación e inspección de maquinaria industrial con fallos). Es una familia de datasets acústicos desarrollados por el grupo de investigación y desarrollo de **Hitachi, Ltd.**, en Japón, entre 2019 y 2022, para estudiar la detección automática de sonidos anómalos (*Anomalous Sound Detection*, ASD).

Los conjuntos de datos contienen grabaciones de máquinas físicas reales, tanto en condiciones normales como con anomalías reproducidas experimentalmente. Abarcan seis tipos de maquinaria o componentes industriales: ventiladores, bombas, válvulas, guías lineales, cajas de engranajes y rodamientos. Los sonidos de las máquinas se combinan con ruido ambiental industrial para representar condiciones acústicas más próximas a las de una fábrica, sin que ello implique que todas las grabaciones se hayan realizado directamente en líneas de producción.

La familia comprende tres datasets diferenciados: **MIMII (2019)**, centrado en la detección de anomalías en presencia de ruido; **MIMII-DUE (2021)**, orientado a la adaptación a cambios de dominio; y **MIMII-DG (2022)**, dirigido a la generalización ante condiciones operativas y ambientales diferentes. No son tres particiones de un único dataset, sino tres recursos de investigación complementarios.

Su finalidad industrial es facilitar la monitorización no invasiva de equipos mediante micrófonos, identificar posibles fallos mecánicos y contribuir al mantenimiento basado en el estado de la maquinaria. El reto consiste en distinguir los cambios acústicos provocados por una anomalía de aquellos debidos a variaciones normales, como la velocidad, la carga o el ruido de fondo.
""")
st.info('Los sonidos de maquinaria proceden de equipos físicos. Se recrean condiciones de fallo y se mezclan grabaciones de ruido industrial real. No se debe interpretar el conjunto como un historial de averías espontáneas en fábricas identificadas.')
tabs=st.tabs(['Origen e historia','Maquinaria','Adquisición de audio','Fuentes'])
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
                    st.markdown(f'### {m["name"]}'); gallery(m, "overview"); st.write(m['desc'])
    st.caption('Usa las flechas de cada galería para recorrer la fotografía y los esquemas de componentes.')
    st.divider(); st.header('Ficha técnica de cada máquina')
    mode=st.radio('Visualización',['Todas las máquinas','Seleccionar una máquina'],horizontal=True)
    selected=MACHINES
    if mode=='Seleccionar una máquina':
        choice=st.selectbox('Máquina',[x['name'] for x in MACHINES],key='mimii_detail_machine')
        selected=[m for m in MACHINES if m['name']==choice]
    for m in selected:
        st.subheader(f'{m["name"]} · {m["en"]}')
        l,r=st.columns([1,2])
        with l: gallery(m, "detail")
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
    st.write('La SNR compara la potencia del sonido de la máquina con la del ruido de fondo. Cuanto menor es, más difícil puede ser escuchar la máquina entre los demás sonidos.')
    snr=st.select_slider('SNR de MIMII (dB)',options=[-6,0,6],value=0)
    st.info({-6:'−6 dB: el ruido tiene aproximadamente cuatro veces la potencia de referencia de la máquina.',0:'0 dB: máquina y ruido tienen la misma potencia de referencia.',6:'+6 dB: la máquina tiene aproximadamente cuatro veces la potencia del ruido.'}[snr])
    power=pd.DataFrame({'Componente':['Máquina (referencia)','Ruido'],'Potencia relativa':[1,10**(-snr/10)]})
    st.altair_chart(alt.Chart(power).mark_bar().encode(x=alt.X('Potencia relativa:Q',title='Potencia relativa'),y=alt.Y('Componente:N',title=None),color=alt.Color('Componente:N',scale=alt.Scale(range=['#287e72','#d18b45']),legend=None),tooltip=['Componente','Potencia relativa']).properties(height=120),use_container_width=True)
    st.caption('Ejemplo teórico: la potencia de referencia de la máquina es 1. No es una medición de un WAV concreto.')
    st.warning('Los tres SNR del MIMII original reutilizan las mismas grabaciones base: no deben repartirse aleatoriamente entre entrenamiento y prueba como si fueran independientes.')
    st.markdown('#### Procedencia geográfica del ruido')
    st.write('Los artículos indican ruido registrado en varias fábricas reales; DG diferencia fuentes A, B y C. No publican nombres ni coordenadas de las fábricas. Tampoco se ha establecido el fabricante o modelo comercial de todas las unidades ensayadas.')
    cite(PAPERS)
with tabs[3]:
    st.header('Documentación y fuentes públicas')
    for name in PAPERS:
        with st.container(border=True):
            st.subheader(name); st.markdown(f'[Publicación científica]({PAPERS[name]}) · [Descarga y licencia en Zenodo]({DATA[name]})')
    st.markdown(f'[Hitachi — Central Research Laboratory]({HITACHI}) · [MIMII baseline](https://github.com/MIMII-hitachi/mimii_baseline) · [DCASE 2021 Task 2](https://dcase.community/challenge2021/task-unsupervised-detection-of-anomalous-sounds)')
    st.warning('Revisar las licencias de cada edición en Zenodo antes de reutilizar audios o derivados, especialmente las restricciones no comerciales de DUE/DG y las condiciones de atribución. Esta página no distribuye audio ni documentación interna.')
    st.markdown('**Trazabilidad:** los montajes, ejemplos de fallos y escenarios se basan en los artículos; las aplicaciones, componentes habituales y consecuencias acústicas son explicaciones técnicas generales. Las fotografías proceden de Wikimedia Commons y son ilustrativas. Los esquemas de componentes son ilustraciones técnicas propias; el gráfico SNR es teórico.')
st.divider(); st.caption('OHIKO · MIMII | Documentación de contexto industrial. Sin archivos de audio ni datos privados.')
