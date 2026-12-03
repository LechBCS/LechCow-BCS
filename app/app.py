"""Aplicación local para estimar el BCS de vacas Holstein del CAETEC.

Correr desde la carpeta app/:  streamlit run app.py
El historial se guarda en app/registros/historial.csv (no se sube al repositorio).
"""
import base64
import hashlib
import io
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline import ALERTA, Modelo

BAJO, ALTO = ALERTA
HISTORIAL = Path(__file__).parent / 'registros' / 'historial.csv'
COLUMNAS = ['fecha', 'arete', 'foto', 'bcs', 'bcs_continuo', 'id_foto']
EXTENSIONES = {'.jpg', '.jpeg', '.png', '.heic'}
POR_PAGINA = 10
ESTILOS = """
<style>
#MainMenu, footer, [data-testid="stDecoration"] { display: none; }
[data-testid="stApp"] { background: #FDFDFB url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%201600%201000%22%20preserveAspectRatio%3D%22xMidYMid%20slice%22%3E%3Cpath%20d%3D%22M306%20229C284%20253%20242%20280%20219%20297C195%20313%20187%20323%20164%20327C140%20330%20118%20324%2077%20319C36%20313%20-53%20311%20-84%20295C-115%20278%20-83%20242%20-108%20220C-133%20198%20-227%20188%20-235%20161C-244%20134%20-160%2099%20-159%2058C-158%2018%20-236%20-57%20-230%20-80C-225%20-104%20-159%20-90%20-126%20-81C-92%20-73%20-62%20-38%20-28%20-27C5%20-16%2046%20-20%2075%20-15C104%20-11%20121%20-10%20148%20-1C175%209%20204%2017%20238%2043C272%2068%20340%20121%20351%20152C362%20183%20328%20205%20306%20229Z%22%20fill%3D%22%23202322%22/%3E%3Cpath%20d%3D%22M347%20791C356%20811%20362%20851%20348%20876C333%20901%20291%20908%20262%20939C233%20969%20207%201042%20174%201060C140%201078%2088%201059%2063%201048C37%201036%2035%201011%2021%20993C7%20976%20-6%20964%20-23%20944C-41%20923%20-80%20897%20-84%20872C-88%20847%20-62%20823%20-47%20794C-32%20764%20-12%20707%208%20697C28%20686%2038%20729%2074%20730C110%20731%20186%20699%20223%20703C259%20707%20272%20738%20293%20753C314%20768%20338%20770%20347%20791Z%22%20fill%3D%22%23202322%22/%3E%3Cpath%20d%3D%22M1866%20495C1850%20518%201790%20575%201770%20597C1750%20619%201774%20607%201748%20628C1722%20649%201643%20718%201614%20723C1586%20729%201596%20678%201577%20661C1559%20643%201534%20636%201506%20618C1477%20600%201433%20572%201406%20552C1379%20532%201362%20520%201345%20500C1327%20481%201301%20460%201301%20435C1300%20410%201319%20374%201340%20352C1361%20330%201395%20314%201426%20303C1456%20291%201479%20293%201522%20281C1564%20269%201646%20235%201682%20229C1719%20223%201725%20224%201741%20243C1756%20263%201755%20309%201776%20345C1797%20381%201851%20432%201866%20457C1881%20482%201882%20472%201866%20495Z%22%20fill%3D%22%23202322%22/%3E%3Cpath%20d%3D%22M1511%20-25C1503%20-13%201461%204%201437%2016C1413%2028%201387%2045%201367%2048C1346%2051%201336%2037%201314%2035C1293%2033%201261%2044%201239%2036C1218%2028%201193%205%201185%20-12C1178%20-29%201184%20-48%201197%20-64C1209%20-80%201239%20-98%201260%20-109C1280%20-121%201300%20-137%201320%20-134C1339%20-132%201347%20-105%201375%20-92C1402%20-80%201463%20-70%201486%20-59C1508%20-47%201519%20-37%201511%20-25Z%22%20fill%3D%22%23202322%22/%3E%3Cpath%20d%3D%22M1576%20939C1586%20959%201636%20976%201642%20994C1648%201012%201639%201028%201614%201048C1590%201068%201525%201107%201496%201117C1467%201126%201464%201096%201441%201103C1418%201110%201380%201158%201358%201158C1335%201159%201318%201124%201306%201105C1293%201086%201274%201068%201283%201045C1292%201023%201342%20992%201360%20971C1378%20949%201370%20925%201388%20915C1406%20905%201435%20918%201467%20911C1499%20905%201562%20870%201580%20875C1598%20880%201565%20919%201576%20939Z%22%20fill%3D%22%23202322%22/%3E%3C/svg%3E") center / cover no-repeat fixed; }
.block-container { max-width: 1000px; margin-top: 2.5rem; margin-bottom: 2.5rem; padding: 2.5rem 3rem 2rem; background: #FDFDFB; border: 1px solid #E3E6E0; border-radius: 20px; }
[data-testid="stHeader"] { background: transparent; }
.encabezado { display: flex; align-items: center; justify-content: space-between; gap: 2rem; }
.encabezado img { width: 170px; height: auto; flex-shrink: 0; }
@media (max-width: 640px) { .encabezado img { display: none; } }
.encabezado h1 { font-size: 2.1rem; font-weight: 650; letter-spacing: -0.01em; margin: 0 0 .35rem; }
.encabezado p { color: #4A514D; max-width: 62ch; margin: 0; line-height: 1.5; }
[class*="st-key-fila"] { border-bottom: 1px solid #D9DCD6; padding: 1.1rem 0; }
.puntaje { font-size: 2.8rem; font-weight: 650; line-height: 1; font-variant-numeric: tabular-nums; }
.estado { margin-top: .35rem; font-size: .95rem; font-weight: 600; }
.estado.bajo { color: #B23A2E; } .estado.normal { color: #3C6E47; } .estado.alto { color: #A8641C; }
.detalle { color: #6B726E; font-size: .85rem; margin-top: .25rem; }
.regla { position: relative; height: 54px; margin-top: .6rem; }
.regla .eje { position: absolute; top: 18px; left: 0; right: 0; height: 6px; background: #E3E6E0; border-radius: 3px; }
.regla .banda { position: absolute; top: 18px; height: 6px; background: #9DBFA5; border-radius: 3px; }
.regla .marca { position: absolute; top: 9px; width: 4px; height: 24px; margin-left: -2px; border-radius: 2px; background: #202322; }
.regla .num { position: absolute; top: 34px; transform: translateX(-50%); font-size: .75rem; color: #6B726E;
              font-variant-numeric: tabular-nums; }
.etiqueta { background: radial-gradient(circle at 50% 11px, #F7F8F6 4px, #C99B12 5px, #C99B12 6px, #F2C230 7px);
    border: 2px solid #C99B12; border-radius: 22px 22px 9px 9px; height: 4.1rem; box-sizing: border-box;
    padding-top: 1.4rem; text-align: center; font-weight: 700; font-size: 1.3rem; font-variant-numeric: tabular-nums; }
.centrado { text-align: center; }
[class*="st-key-arete"] div:has(input) { height: auto; overflow: visible; background: transparent; border: none; }
[class*="st-key-arete"] input { color: #202322; border: 2px solid #C99B12; border-radius: 22px 22px 9px 9px;
    background: radial-gradient(circle at 50% 11px, #F7F8F6 4px, #C99B12 5px, #C99B12 6px, #F2C230 7px);
    font-weight: 700; font-size: 1.3rem; text-align: center; font-variant-numeric: tabular-nums;
    padding: 1.4rem .5rem .5rem; height: 4.1rem; box-sizing: border-box; }
[class*="st-key-arete"] input::placeholder { color: #8A6A08; font-weight: 500; font-size: 1rem; }
.pie { color: #6B726E; font-size: .8rem; margin-top: 2.5rem; max-width: 70ch; line-height: 1.5; }
</style>
"""


def estado(bcs):
    if bcs < BAJO:
        return 'Baja condición', 'bajo'
    if bcs > ALTO:
        return 'Alta condición', 'alto'
    return 'Normal', 'normal'


def regla(bcs):
    """Escala de BCS de 1 a 5 con el rango normal sombreado y una marca en el valor estimado."""
    x = lambda v: (min(max(v, 1), 5) - 1) / 4 * 100
    numeros = ''.join(f'<span class="num" style="left:{x(v)}%">{v:g}</span>' for v in (1, 2, BAJO, ALTO, 4, 5))
    return (f'<div class="regla"><div class="eje"></div>'
            f'<div class="banda" style="left:{x(BAJO)}%;width:{x(ALTO) - x(BAJO)}%"></div>'
            f'<div class="marca" style="left:{x(bcs)}%"></div>{numeros}</div>')


def leer_historial():
    if not HISTORIAL.exists():
        return pd.DataFrame(columns=COLUMNAS)
    df = pd.read_csv(HISTORIAL, dtype={'arete': str, 'id_foto': str}, keep_default_na=False)
    return df.reindex(columns=COLUMNAS, fill_value='')          # historiales viejos traían la columna estado


def escribir_historial(df):
    HISTORIAL.parent.mkdir(exist_ok=True)
    df[COLUMNAS].to_csv(HISTORIAL, index=False)


def miniatura(img):
    im = img.copy()
    im.thumbnail((160, 160))
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=80)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def duracion(seg):
    return f'{seg / 60:.0f} min' if seg >= 90 else f'{seg:.0f} s'


def elegir_carpeta():
    """Abre el selector de carpetas del sistema en esta computadora (la app corre en local). None si se cancela."""
    titulo = 'Elige la carpeta con las fotos de las vacas'
    if sys.platform == 'darwin':          # Finder; se abre al frente de la ventana activa
        cmd = ['/usr/bin/osascript', '-e', 'tell me to activate',
               '-e', f'POSIX path of (choose folder with prompt "{titulo}")']
    elif sys.platform == 'win32':
        cmd = ['powershell', '-NoProfile', '-STA', '-Command',
               'Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; '
               f'$d.Description = "{titulo}"; if ($d.ShowDialog() -eq "OK") {{ $d.SelectedPath }}']
    else:
        cmd = ['zenity', '--file-selection', '--directory', f'--title={titulo}']
    try:
        # close_fds=False y ruta absoluta: Python usa posix_spawn en vez de fork; en macOS el fork del servidor
        # (que ya cargó las librerías de red de Apple) se cae con un segfault
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, close_fds=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        raise RuntimeError('No se pudo abrir el selector de carpetas en esta computadora.')
    ruta = r.stdout.strip()
    if r.returncode != 0 and r.stderr and '-128' not in r.stderr:      # -128 = el usuario canceló (macOS)
        raise RuntimeError('El sistema no dejó abrir el selector de carpetas (revisa los permisos de '
                           'Automatización en Ajustes del Sistema).')
    return Path(ruta) if r.returncode == 0 and ruta else None


def usar_carpeta_elegida():
    try:
        carpeta = elegir_carpeta()
    except RuntimeError as e:
        st.session_state.error_selector = str(e)
        return
    if carpeta:
        st.session_state.carpeta = carpeta


@st.cache_resource(show_spinner='Cargando el modelo. La primera vez tarda unos minutos.')
def cargar_modelo():
    return Modelo()


def analizar(fuentes):
    """fuentes: lista de (clave, nombre, leer). Analiza solo las fotos que no estén ya en la sesión.

    Cada resultado se guarda en cuanto sale, así que si la página se recarga a medio lote no se pierde lo hecho.
    """
    vistas, res = st.session_state.vistas, st.session_state.resultados
    nuevas = [f for f in fuentes if f[0] not in vistas]
    if not nuevas:
        return
    modelo = cargar_modelo()
    barra, t0 = st.progress(0.0, text=f'Analizando {len(nuevas)} fotos'), time.time()
    for k, (clave, nombre, leer) in enumerate(nuevas, 1):
        datos = leer()
        id_foto = hashlib.sha256(datos).hexdigest()[:16]
        if id_foto not in res:
            try:
                r = modelo.predecir(io.BytesIO(datos))
            except FileNotFoundError:
                raise
            except Exception:                                   # foto dañada o formato no soportado
                r = {'error': 'no se pudo abrir la foto'}
            res[id_foto] = {'foto': nombre, 'arete': '', **({'error': r['error']} if 'error' in r else {
                'bcs': r['bcs'], 'bcs_continuo': r['bcs_continuo'], 'revisar': r['confianza_deteccion'] < 0.5,
                'miniatura': miniatura(r['recorte'])})}
        vistas[clave] = id_foto
        falta = (time.time() - t0) / k * (len(nuevas) - k)
        barra.progress(k / len(nuevas), text=f'Analizando {k} de {len(nuevas)} · faltan unos {duracion(falta)}')
    barra.empty()


st.set_page_config(page_title='Condición corporal · CAETEC', page_icon=str(Path(__file__).parent / 'icono.webp'),
                   layout='wide')
st.html(ESTILOS)
LOGO = base64.b64encode((Path(__file__).parent / 'logo.webp').read_bytes()).decode()
st.html('<div class="encabezado"><div><h1>Condición corporal</h1><p>Analiza fotos de la vista trasera, una por '
        'una o una carpeta completa, y guarda los resultados en el historial. El resultado orienta al veterinario; '
        'no lo reemplaza.</p></div>'
        f'<img src="data:image/webp;base64,{LOGO}" alt="Vacalificador 42"></div>')

st.session_state.setdefault('resultados', {})   # id_foto → resultado de la sesión
st.session_state.setdefault('vistas', {})       # foto subida o archivo de la carpeta → id_foto
historial = leer_historial()
nueva, registro = st.tabs(['Nueva sesión', f'Historial ({len(historial)})'])

with nueva:
    subir, carpeta_tab = st.tabs(['Subir fotos', 'Analizar una carpeta'])
    with subir:
        fotos = st.file_uploader('Fotos de la vista trasera (JPG, PNG o HEIC)', type=[e[1:] for e in EXTENSIONES],
                                 accept_multiple_files=True)
        st.caption('Para más de 50 fotos usa «Analizar una carpeta»: es más rápido y no llena la memoria.')
    with carpeta_tab:
        st.button('Elegir carpeta…', type='primary', on_click=usar_carpeta_elegida,
                  help='Abre el explorador de archivos de esta computadora. Se leen también las subcarpetas.')
        if 'carpeta' in st.session_state:
            st.caption(f'Carpeta: {st.session_state.carpeta}')
        if 'error_selector' in st.session_state:
            st.warning(st.session_state.pop('error_selector'))
    fuentes = [(f.file_id, f.name, f.getvalue) for f in (fotos or [])]
    if 'carpeta' in st.session_state:
        archivos = sorted(p for p in st.session_state.carpeta.rglob('*') if p.suffix.lower() in EXTENSIONES)
        fuentes += [(str(p), p.name, p.read_bytes) for p in archivos]
    try:
        analizar(fuentes)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    if 'mensaje' in st.session_state:
        st.success(st.session_state.pop('mensaje'))

    res = st.session_state.resultados
    validos = {i: r for i, r in res.items() if 'error' not in r}
    for error, consejo in [('No se detectó ninguna vaca', 'Tómalas de nuevo con la vaca completa y de espaldas.'),
                           ('no se pudo abrir la foto', 'Revisa que sean fotos JPG, PNG o HEIC y que no estén dañadas.')]:
        nombres = [r['foto'] for r in res.values() if r.get('error', '').startswith(error)]
        if nombres:
            st.warning(f'{error[0].upper() + error[1:]} en {len(nombres)} archivo(s): {", ".join(nombres[:8])}'
                       f'{"…" if len(nombres) > 8 else ""}. {consejo}')

    if validos:
        guardadas = dict(zip(historial['id_foto'], historial['arete']))
        pendientes = [i for i in validos if i not in guardadas]

        def copiar_arete(i):
            res[i]['arete'] = st.session_state[f'arete_{i}'].strip()

        paginas = -(-len(validos) // POR_PAGINA)
        pagina = st.number_input(f'Página (de {paginas})', 1, paginas, 1) if paginas > 1 else 1
        for i in list(validos)[(pagina - 1) * POR_PAGINA: pagina * POR_PAGINA]:
            r = validos[i]
            with st.container(key=f'fila_{i}'):
                foto_col, puntaje_col, regla_col, arete_col = st.columns([1.1, 1, 2.4, 1.1], vertical_alignment='center')
                foto_col.image(r['miniatura'], width=150)
                texto, clase = estado(r['bcs'])
                aviso = '<div class="detalle">Revisa el recorte: la detección es poco segura.</div>' if r['revisar'] else ''
                puntaje_col.html(f'<div class="puntaje">{r["bcs"]:.2f}</div><div class="estado {clase}">{texto}</div>'
                                 f'<div class="detalle">{r["foto"]}</div>{aviso}')
                regla_col.html(regla(r['bcs_continuo']))
                if i in guardadas:
                    arete_col.html(f'<div class="etiqueta">{guardadas[i] or "—"}</div>'
                                   '<div class="detalle centrado">Guardada en el historial</div>')
                else:
                    st.session_state.setdefault(f'arete_{i}', r['arete'])
                    arete_col.text_input('Arete', key=f'arete_{i}', placeholder='Núm.', max_chars=12,
                                         on_change=copiar_arete, args=(i,))

        if pendientes and st.button('Guardar en el historial', type='primary'):
            ahora = datetime.now().strftime('%Y-%m-%d %H:%M')
            filas = pd.DataFrame([{'fecha': ahora, 'arete': res[i]['arete'], 'foto': res[i]['foto'],
                                   'bcs': res[i]['bcs'], 'bcs_continuo': res[i]['bcs_continuo'], 'id_foto': i}
                                  for i in pendientes])
            escribir_historial(pd.concat([historial, filas], ignore_index=True))
            st.session_state.mensaje = f'Se guardaron {len(filas)} fotos en el historial.'
            st.rerun()
    elif not res:
        st.caption('Toma la foto de pie detrás de la vaca, con el animal completo en la imagen.')

with registro:
    if historial.empty:
        st.caption('Aún no hay fotos guardadas. Analiza fotos en Nueva sesión y guárdalas en el historial.')
    else:
        buscar = st.text_input('Buscar arete', placeholder='Ej. 1532')
        vista = historial[historial['arete'].str.contains(buscar.strip(), case=False, na=False)] if buscar else historial
        guardar_col, bajar_col, _ = st.columns([1, 1.4, 3])
        bajar_col.download_button('Descargar historial (CSV)', historial[COLUMNAS[:-1]].to_csv(index=False).encode('utf-8'),
                                  f'bcs_historial_{datetime.now():%Y%m%d}.csv', 'text/csv', type='primary')
        editado = st.data_editor(
            vista.sort_values('fecha', ascending=False), hide_index=True, width='stretch', num_rows='delete',
            column_order=['fecha', 'arete', 'foto', 'bcs', 'bcs_continuo'],
            disabled=['fecha', 'foto', 'bcs', 'bcs_continuo'],
            column_config={'fecha': 'Fecha', 'arete': 'Arete', 'foto': 'Foto',
                           'bcs': st.column_config.NumberColumn('BCS', format='%.2f'),
                           'bcs_continuo': st.column_config.NumberColumn('BCS continuo', format='%.2f')})
        if guardar_col.button('Guardar cambios', help='Guarda aretes corregidos y filas borradas'):
            escribir_historial(pd.concat([historial.drop(vista.index), editado], ignore_index=True))
            st.toast('Cambios guardados.')
            st.rerun()

st.html('<p class="pie">Modelo: DINOv2-L con regresión Ridge sobre el recorte de la vaca (SAM y CLAHE). '
        'Error medio en prueba de 0.21 puntos de BCS; tiende a subestimar a las vacas con BCS de 3.25 o más. '
        'Las fotos se procesan en esta computadora y no se envían a internet.</p>')
