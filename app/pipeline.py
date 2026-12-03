"""Inferencia del modelo final: foto → BCS estimado.

Detector YOLO (caja de la vaca) → SAM 2.1 + CLAHE (recorte) → DINOv2-L congelado → Ridge.
El recorte reproduce notebooks/2_recortes/SAM.ipynb y las características
notebooks/4_modelado_dinov2/DINOv2_Ridge_BCS.ipynb; si cambian allá, hay que cambiarlos aquí.
"""
import io
from pathlib import Path

import cv2
import joblib
import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import SAM, YOLO

register_heif_opener()

PESOS = Path(__file__).parent / 'pesos'
MARGEN, TAM_RECORTE, GRIS, DILATAR = 0.05, 512, (114, 114, 114), 0.01   # igual que SAM.ipynb
PASO, ESCALA = 0.25, (1.0, 5.0)
ALERTA = (2.75, 3.50)            # fuera de este rango la vaca se marca para revisión del veterinario
MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESV = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def abrir(archivo):
    """Abre JPG/PNG/HEIC, aplica la orientación del teléfono y regresa RGB como arreglo."""
    with Image.open(archivo) as im:
        return np.array(ImageOps.exif_transpose(im).convert('RGB'))


def redondear(bcs):
    return float(np.clip(round(bcs / PASO) * PASO, *ESCALA))


class Modelo:
    def __init__(self, pesos=PESOS):
        self.disp = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        art = joblib.load(pesos / 'dinov2_l_ridge.joblib')
        self.ridge, self.tam = art['modelo'], art['tamano']
        self.dino = timm.create_model(art['extractor'], pretrained=True, num_classes=0,
                                      img_size=self.tam).eval().to(self.disp)
        self.sam = SAM(str(pesos / 'sam2.1_b.pt'))           # se descarga sola la primera vez
        self.ruta_detector, self.detector = pesos / 'detector.pt', None
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def detectar(self, img):
        """Caja (x1, y1, x2, y2) de la vaca con mayor confianza, o None."""
        if self.detector is None:                            # se carga al primer uso
            if not self.ruta_detector.exists():
                raise FileNotFoundError(f'Falta el detector: copia best.pt como {self.ruta_detector}')
            self.detector = YOLO(str(self.ruta_detector))
        r = self.detector(np.ascontiguousarray(img[..., ::-1]), verbose=False)[0]
        if not len(r.boxes):
            return None, 0.0
        i = int(r.boxes.conf.argmax())
        return tuple(r.boxes.xyxy[i].tolist()), float(r.boxes.conf[i])

    def mascara(self, img, caja):
        r = self.sam(np.ascontiguousarray(img[..., ::-1]), bboxes=[list(caja)], verbose=False)[0]
        m = r.masks.data[0].cpu().numpy().astype(np.uint8)
        n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 2:                                            # quita fragmentos < 2 % de la máscara
            total = stats[1:, cv2.CC_STAT_AREA].sum()
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < 0.02 * total:
                    m[etiquetas == i] = 0
        lado = max(1, round(DILATAR * max(caja[2] - caja[0], caja[3] - caja[1])))
        m = cv2.dilate(m, np.ones((2 * lado + 1, 2 * lado + 1), np.uint8))
        x1, y1, x2, y2 = [round(v) for v in caja]
        dentro = np.zeros_like(m)
        dentro[y1:y2, x1:x2] = 1
        return (m & dentro).astype(bool)

    def recortar(self, img, caja):
        """Recorte con máscara + CLAHE, centrado en 512 × 512 con relleno gris."""
        mask = self.mascara(img, caja)
        w, h = caja[2] - caja[0], caja[3] - caja[1]
        x1, y1 = max(0, round(caja[0] - MARGEN * w)), max(0, round(caja[1] - MARGEN * h))
        x2, y2 = min(img.shape[1], round(caja[2] + MARGEN * w)), min(img.shape[0], round(caja[3] + MARGEN * h))
        rec, m = img[y1:y2, x1:x2], mask[y1:y2, x1:x2]
        lab = cv2.cvtColor(rec, cv2.COLOR_RGB2LAB)
        lab[..., 0] = self.clahe.apply(lab[..., 0])
        arr = np.where(m[..., None], cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), np.array(GRIS, np.uint8))
        im = Image.fromarray(arr)
        esc = TAM_RECORTE / max(im.size)
        im = im.resize((max(1, round(im.width * esc)), max(1, round(im.height * esc))), Image.LANCZOS)
        lienzo = Image.new('RGB', (TAM_RECORTE, TAM_RECORTE), GRIS)
        lienzo.paste(im, ((TAM_RECORTE - im.width) // 2, (TAM_RECORTE - im.height) // 2))
        # En entrenamiento el recorte se guardó como JPEG (calidad 95) antes de extraer características
        buf = io.BytesIO()
        lienzo.save(buf, 'JPEG', quality=95)
        return Image.open(buf).convert('RGB')

    @torch.no_grad()
    def caracteristicas(self, recorte):
        x = np.array(recorte.resize((self.tam, self.tam), Image.BICUBIC))
        x = ((torch.from_numpy(x[None]).permute(0, 3, 1, 2).float() / 255 - MEDIA) / DESV).to(self.disp)

        def cls_y_parches(t):
            t = self.dino.forward_features(t)
            return torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)

        return ((cls_y_parches(x) + cls_y_parches(torch.flip(x, dims=[3]))) / 2).float().cpu().numpy()

    def predecir(self, archivo, caja=None):
        """BCS de una foto. `caja` permite usar una caja conocida en lugar del detector."""
        img = abrir(archivo)
        confianza = 1.0
        if caja is None:
            caja, confianza = self.detectar(img)
            if caja is None:
                return {'error': 'No se detectó ninguna vaca en la foto'}
        recorte = self.recortar(img, caja)
        bcs = float(self.ridge.predict(self.caracteristicas(recorte))[0])
        return {'bcs': redondear(bcs), 'bcs_continuo': round(bcs, 3), 'alerta': not ALERTA[0] <= redondear(bcs) <= ALERTA[1],
                'confianza_deteccion': round(confianza, 2), 'recorte': recorte}
