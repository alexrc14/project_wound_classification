# =========================================================================
# PROYECTO: APLICACIÓN DE IA PARA CLASIFICACIÓN DE HÉRIDAS
# =========================================================================
# INSTITUTO TECNOLÓGICO DE CHIHUAHUA
# CARRERA:      ING. ELECTRÓNICA - IA EN SISTEMAS EMBEBIDOS
# MATERIA:      SISTEMAS BASADOS EN IA
# DOCENTE:      SERGIO ARMANDO MEDINA GONZÁLEZ
#
# AUTORES:
#               - SERGIO LEONARDO MARQUEZ MANCINAS      22061022
#               - ABDIEL ALEJANDRO RODRÍGUEZ CORONADO   22061055
#               - JATZIRI DENNISE ROMERO BUSTILLOS      22061040
#
# PERIODO:      AGO-DIC 2026
# ARCHIVO:      server_main.py
# FECHA:        04-DIC-2026

# =========================================================================
# DESCRIPCIÓN DEL PROGRAMA:
# =========================================================================
# Este programa implementa un servidor HTTP basado en FastAPI que expone
# un servicio de clasificación de imágenes de heridas cutáneas. El servidor
# carga un modelo de Deep Learning al iniciar, recibe imágenes mediante
# peticiones multipart/form-data, ejecuta la inferencia y devuelve la clase
# predicha junto con su probabilidad, el nivel de urgencia y una
# recomendación asociada.
#
# Adicionalmente, el servidor sirve los archivos estáticos del frontend
# (HTML, CSS, JS e imágenes) para que el cliente pueda consumir la API sin
# necesidad de un servidor web separado.

# =========================================================================
# CÓMO USAR EL PROGRAMA:
# =========================================================================
# 1. EJECUCIÓN DEL SERVIDOR:
#   - Abrir una terminal y ubicarse en la carpeta 'server' del proyecto:
#       cd project_wound_classification\server
#   - Ejecutar el servidor con Uvicorn:
#       python -m uvicorn server_programs.server_main:app --reload --host 0.0.0.0 --port 8001
#   - La opción --reload habilita la recarga automática al modificar el código.
#   - La opción --host 0.0.0.0 permite el acceso desde otros dispositivos en la red.
#
# 2. ACCESO AL SERVICIO:
#   - Documentación interactiva de la API: http://localhost:8001/docs
#   - Interfaz web del cliente:            http://localhost:8001/app/
#   - Acceso desde otros dispositivos:     http://<IP_LOCAL>:8001/app/
#     (La IP local se imprime automáticamente en consola al iniciar el servidor.)
#
# 3. NOTAS:
#   - El frontend se sirve directamente desde el backend, por lo que ya no
#     es necesario ejecutar 'python -m http.server' en otra terminal.
#   - La ruta del modelo puede sobrescribirse mediante la variable de
#     entorno WOUND_MODEL_PATH.

# =========================================================================
# ÍNDICE:
# =========================================================================
#   1. Configuración de rutas
#   2. Objetos y funciones secundarias
#   3. Ciclo de vida de la aplicación
#   4. Configuración de la aplicación
#   5. Rutas y endpoints




# =========================================================================
# LIBRERÍAS:
# =========================================================================

import os
import socket
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Importamos las variables y funciones desde tu módulo de clasificación
from .image_classification import (
    DEFAULT_CLASSES,
    DEFAULT_MODEL_DIR_PATH,
    DEFAULT_MODEL_NAME,
    classify_image,
    load_model,
)
from .server_recommendations import RecommendationDetail, get_recommendation_payload




# =========================================================================
# 1. CONFIGURACIÓN DE RUTAS
# =========================================================================

# Se usan rutas relativas basadas en la ubicación de este archivo (server_programs)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.dirname(BASE_DIR)  # Sube un nivel a la carpeta 'server'

# Apunta a: server/model/modelo_D_mobilenetv3_ncp_v4/
MODEL_DIR_PATH = os.path.join(SERVER_DIR, 'model', 'modelo_D_mobilenetv3_ncp_v4')

# Se construye la ruta completa del modelo
MODEL_PATH = os.environ.get(
    "WOUND_MODEL_PATH",
    os.path.join(MODEL_DIR_PATH, DEFAULT_MODEL_NAME)
)

# Ruta a la carpeta client_programs
CLIENT_DIR = os.path.join(SERVER_DIR, 'client_programs')




# =========================================================================
# 2. OBJETOS Y FUNCIONES SECUNDARIAS
# =========================================================================

# Diccionario global que almacena el estado del servidor (modelo cargado).
state: dict = {"model": None}


# ==== 2.1. MODELO DE RESPUESTA DE LA API ====

class PredictionResponse(BaseModel):
    '''
    Modelo de respuesta de la API para el endpoint de predicción.

    Atributos:
        wound_type (str): Nombre legible de la clase de herida predicha.
        confidence (float): Probabilidad asociada a la clase predicha.
        urgency_level (str): Nivel de urgencia recomendado.
        recommendation (RecommendationDetail): Detalle de la recomendación.
    '''
    wound_type: str
    confidence: float
    urgency_level: str
    recommendation: RecommendationDetail


# ==== 2.2. OBTENCIÓN DE LA IP LOCAL ====

def get_local_ip():
    '''
    Obtiene la dirección IPv4 local de la máquina abriendo un socket UDP
    temporal. Esto funciona independientemente de si está conectado a Wi-Fi,
    Ethernet o generando un Hotspot.

    Retorna:
        str: Dirección IPv4 local de la máquina. Retorna '127.0.0.1' si no
             se puede resolver la interfaz de red.
    '''
    # Se crea un socket UDP temporal (no envía tráfico real).
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Se usa una dirección externa para que el SO resuelva la interfaz activa.
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        # Si falla la resolución, se usa la dirección de loopback.
        ip = "127.0.0.1"
    finally:
        # Se cierra el socket para liberar el recurso.
        s.close()
    return ip


# ==== 2.3. DECODIFICACIÓN DE IMÁGENES ====

def decode_image(image_bytes):
    '''
    Convierte los bytes de una imagen en un arreglo NumPy en formato RGB.

    Parámetros:
        image_bytes (bytes): Contenido binario de la imagen a decodificar.

    Retorna:
        np.ndarray: Imagen decodificada en formato RGB.

    Lanza:
        ValueError: Si la imagen no se puede decodificar con OpenCV.
    '''
    # Se convierte el buffer de bytes en un arreglo NumPy de uint8.
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    # Se decodifica la imagen desde el buffer en formato BGR (formato nativo de OpenCV).
    img_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("No se pudo decodificar la imagen.")
    # Se convierte de BGR a RGB para consistencia con el modelo.
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


# ==== 2.4. CLASIFICACIÓN DE HERIDAS ====

def classify_wound(image_bytes):
    '''
    Ejecuta la inferencia del modelo sobre los bytes de una imagen.

    Parámetros:
        image_bytes (bytes): Contenido binario de la imagen a clasificar.

    Retorna:
        tuple[str, float]: Nombre de la clase predicha y su probabilidad.

    Lanza:
        RuntimeError: Si el modelo no está cargado en el servidor.
    '''
    # Se recupera el modelo desde el estado global.
    model = state.get("model")
    if model is None:
        raise RuntimeError("El modelo no está cargado en el servidor.")

    # Se decodifica la imagen y se ejecuta la inferencia.
    img_rgb = decode_image(image_bytes)
    results = classify_image(model, [img_rgb], classes=DEFAULT_CLASSES)
    # Se extrae la clase predicha y su probabilidad del primer resultado.
    label, prob = results[0]["predicted_class"]
    return label, float(prob)




# =========================================================================
# 3. CICLO DE VIDA DE LA APLICACIÓN
# =========================================================================

# ==== 3.1. GESTIÓN DEL CICLO DE VIDA DEL SERVIDOR ====

@asynccontextmanager
async def lifespan(app: FastAPI):
    '''
    Maneja el ciclo de vida de la aplicación. Carga el modelo al iniciar
    el servidor, imprime las URLs de acceso y libera el modelo al cerrar.

    Parámetros:
        app (FastAPI): Instancia de la aplicación FastAPI (proporcionada
                       automáticamente por el framework).

    Retorna:
        AsyncContextManager: Contexto asíncrono que envuelve la ejecución
                             de la aplicación.
    '''
    print(f"[startup] Cargando modelo desde: {MODEL_PATH}")
    try:
        # Se carga el modelo en memoria y se almacena en el estado global.
        state["model"] = load_model(MODEL_PATH, verbose=True)
        print("[startup] Modelo cargado correctamente.")
    except Exception as e:
        print(f"[startup][ERROR] No se pudo cargar el modelo: {e}")

    # Se obtiene la IP local para mostrar las URLs de acceso.
    local_ip = get_local_ip()
    print("\n" + "="*60)
    print(" SERVIDOR LISTO Y ESCUCHANDO")
    print("="*60)
    print(f" Acceso local (esta PC): http://localhost:8001/app/")
    print(f" Acceso en red (otros):  http://{local_ip}:8001/app/")
    print(f" Documentación API:      http://{local_ip}:8001/docs")
    print("="*60 + "\n")

    # La aplicación queda activa hasta que se detenga el servidor.
    yield
    # Al cerrar, se libera el modelo del estado global.
    state["model"] = None




# =========================================================================
# 4. CONFIGURACIÓN DE LA APLICACIÓN
# =========================================================================

app = FastAPI(title="API Clasificación de Heridas", lifespan=lifespan)

# Se configura CORS para permitir peticiones desde cualquier origen.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)




# =========================================================================
# 5. RUTAS Y ENDPOINTS
# =========================================================================

# ==== 5.1. ENDPOINT DE PREDICCIÓN DE HERIDAS ====

@app.post("/predict", response_model=PredictionResponse)
async def predict_wound(file: UploadFile = File(...)):
    '''
    Recibe una imagen vía multipart/form-data, la valida, ejecuta la
    clasificación en un hilo separado y devuelve la predicción junto
    con la recomendación correspondiente.

    Parámetros:
        file (UploadFile): Archivo de imagen enviado por el cliente.

    Retorna:
        PredictionResponse: Objeto con el tipo de herida, la confianza,
                            el nivel de urgencia y la recomendación.

    Lanza:
        HTTPException: 400 si el archivo no es una imagen válida o está vacío.
        HTTPException: 503 si el modelo no está disponible.
        HTTPException: 500 si ocurre un error durante la inferencia.
    '''
    # Se valida que el archivo recibido sea una imagen.
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen válida.")

    # Se lee el contenido binario del archivo.
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="La imagen está vacía.")

    # Se verifica que el modelo esté cargado antes de continuar.
    if state.get("model") is None:
        raise HTTPException(status_code=503, detail="El modelo no está disponible en el servidor.")

    try:
        # Se ejecuta la inferencia en un hilo separado para no bloquear el event loop.
        raw_label, confidence = await run_in_threadpool(classify_wound, image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en la inferencia: {e}")

    # Se obtiene la etiqueta legible y el payload de recomendación.
    display_label, payload = get_recommendation_payload(raw_label, confidence)

    return PredictionResponse(
        wound_type=display_label,
        confidence=confidence,
        urgency_level=payload["urgency_level"],
        recommendation=payload["recommendation"],
    )


# ==== 5.2. SERVICIO DEL ÍNDICE HTML ====

@app.get("/")
async def serve_index():
    '''
    Sirve el archivo index.html directamente en la raíz del servidor
    para que los usuarios puedan acceder sin escribir /app/.

    Retorna:
        FileResponse: Archivo index.html ubicado en la carpeta del cliente.
    '''
    return FileResponse(os.path.join(CLIENT_DIR, 'index.html'))


# Sirve cualquier otro archivo estático (css, js, imágenes, etc.)
app.mount("/app", StaticFiles(directory=CLIENT_DIR, html=True), name="client")