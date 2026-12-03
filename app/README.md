# Aplicación local de BCS

Aplicación en Streamlit que estima la condición corporal (BCS) de vacas Holstein a partir de fotos de la vista trasera. Corre en una computadora del CAETEC y las fotos no salen de ella.

Flujo: detector YOLO (caja de la vaca) → SAM 2.1 + CLAHE (recorte) → DINOv2-L congelado → Ridge. Es el modelo final del reporte de Evaluation (MAE 0.210 en test).

## Instalación

Requiere Python 3.12. Desde esta carpeta:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Los pesos del modelo ya vienen en `pesos/`:

| Archivo | Qué es |
|---|---|
| `pesos/dinov2_l_ridge.joblib` | Escalador + Ridge del modelo final |
| `pesos/detector.pt` | Detector YOLO de vacas (una clase) |

SAM 2.1 (`sam2.1_b.pt`) y DINOv2-L se descargan solos la primera vez que se abre la aplicación; después ya no necesita internet.

## Cómo tomar las fotos

- De pie, detrás de la vaca, a 2–3 m: que se vea la vaca completa desde la cadera hasta las patas.
- Una sola vaca por foto, de espaldas y parada (no caminando ni echada).
- Con luz de día o buena iluminación; evita contraluz y sombras fuertes sobre la cadera.
- Pasa a la computadora la foto original (JPG o HEIC), por cable, AirDrop o memoria USB. Las apps de mensajería comprimen la foto.
- La frecuencia de las sesiones de fotos la define el CAETEC.

## Uso

```bash
streamlit run app.py
```

Se abre en el navegador. Hay dos formas de cargar fotos (JPG, PNG o HEIC):

- **Subir fotos:** para pocas fotos.
- **Analizar una carpeta:** para lotes grandes (cientos de vacas). Pega la ruta de la carpeta; se leen también las subcarpetas y las fotos se procesan una por una, sin cargarlas todas en memoria. Una barra muestra el avance y el tiempo restante; lo ya analizado no se pierde si la página se recarga.

Los resultados aparecen en una tabla (recorte, BCS, BCS continuo y si conviene revisar el recorte). El arete es opcional y se escribe en la tabla. Arriba de la tabla están **Guardar en el historial** y **Descargar resultados (CSV)**.

El historial se guarda en `registros/historial.csv` y se acumula entre sesiones; una foto ya guardada no se duplica. En la pestaña **Historial** se puede buscar por arete, corregir un arete o borrar filas (**Guardar cambios**) y descargar todo en CSV. El archivo tiene los aretes de las vacas, así que no se sube al repositorio.

[Ver el video de demostración en Google Drive](https://drive.google.com/file/d/1I6E7aKFOGxd0CiETzrhZCsqCxTpsfD0F/view?usp=drive_link)

## Requisitos de la computadora

| | Mínimo | Recomendado |
|---|---|---|
| Memoria (RAM) | 8 GB (el proceso usa ≈ 3.7 GB) | 16 GB |
| Procesador | 4 núcleos, de 2018 o más reciente | 8 núcleos o Apple M1/M2 |
| GPU | No es necesaria | NVIDIA con CUDA: ≈ 10 veces más rápido |
| Disco libre | 5 GB (librerías y modelos) | 10 GB |
| Sistema | Windows 10/11, macOS 12+ o Linux, con Python 3.12 | |

Tiempo medido en un Apple M2 Pro: ≈ 2.4–2.9 s por foto (500 fotos ≈ 20–25 min). En una laptop modesta sin GPU puede tardar el doble o el triple.

Revisa siempre el recorte: si no muestra a la vaca correcta, el BCS de esa foto no es válido.
