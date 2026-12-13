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
# ARCHIVO:      readme.txt
# FECHA:        04-DIC-2026

================================================================================
CLASIFICACIÓN DE HERIDAS CUTÁNEAS (SERVIDOR Y CLIENTE)
================================================================================

Este proyecto implementa un sistema de clasificación de imágenes de heridas 
cutáneas mediante un modelo de Deep Learning (MobileNetV3). El sistema incluye 
un servidor HTTP desarrollado con FastAPI que expone un endpoint para recibir 
imágenes, procesarlas y devolver la clasificación junto con recomendaciones 
médicas. Adicionalmente, el servidor sirve una interfaz web (frontend) para que 
los usuarios puedan interactuar con el modelo desde un navegador.


================================================================================
REQUISITOS PREVIOS
================================================================================

- Sistema Operativo: Windows 11 (probado y verificado).
- Python: Versión 3.13.17. Se puede instalar manualmente desde el sitio oficial 
  de Python o a través de pyenv-win (el proyecto incluye un archivo 
  .python-version para su uso con esta herramienta).
- Git (opcional, para clonar el repositorio).


================================================================================
ESTRUCTURA DEL PROYECTO
================================================================================

A continuación se muestra la estructura de directorios relevante para la 
ejecución del servidor. Todo el código y los recursos necesarios se encuentran 
dentro del directorio 'server':

project_wound_classification/
├── datasets/                (No requerido para ejecución)
├── models/                  (No requerido para ejecución)
└── server/
    ├── .venv/               (Entorno virtual, generado localmente)
    ├── client_programs/     (Archivos HTML, CSS, JS de la interfaz)
    ├── model/               (Pesos del modelo .keras)
    ├── server_programs/     (Código fuente del backend)
    ├── test_images/         (Imágenes de prueba)
    ├── .python-version      (Versión de Python del proyecto)
    ├── readme.txt
    └── requirements_server.txt


================================================================================
INSTALACIÓN Y CONFIGURACIÓN
================================================================================

Siga estos pasos para preparar el entorno de ejecución. Abra una terminal de 
PowerShell y asegúrese de ubicarse en la raíz del proyecto 
(project_wound_classification).

1. Acceder al directorio del servidor y verificar Python:
   
   cd server
   python --version
   where.exe python
   
   (Asegúrese de que los comandos anteriores apunten a una instalación de 
   Python 3.13.17).

2. Crear y activar el entorno virtual:
   
   python -m venv .venv
   .venv\Scripts\activate
   
   (Al activarse, el prompt de la terminal mostrará el prefijo "(.venv)").

3. Actualizar el gestor de paquetes e instalar dependencias:
   
   python -m pip install --upgrade pip
   pip install -r requirements_server.txt


================================================================================
PUESTA EN MARCHA DEL SERVIDOR
================================================================================

Con el entorno virtual activado y las dependencias instaladas, ejecute el 
servidor de desarrollo Uvicorn con el siguiente comando:

python -m uvicorn server_programs.server_main:app --host 0.0.0.0 --port 8001

Al iniciar, la consola mostrará el proceso de carga del modelo de Deep Learning 
y las direcciones de acceso. El resultado esperado en consola es similar al 
siguiente:

INFO:     Started server process [48992]
INFO:     Waiting for application startup.
[startup] Cargando modelo desde: C:\...\modelo_D_mobilenetv3_ncp_v4.keras
...
Modelo cargado con éxito.
[startup] Modelo cargado correctamente.

============================================================
 SERVIDOR LISTO Y ESCUCHANDO
============================================================
 Acceso local (esta PC): http://localhost:8001/app/
 Acceso en red (otros):  http://192.168.3.153:8001/app/
 Documentación API:      http://192.168.3.153:8001/docs
============================================================

INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8001 (Press CTRL+C to quit).


================================================================================
USO DE LA APLICACIÓN
================================================================================

1. Acceso local: Abra un navegador web en la misma computadora y diríjase a 
   http://localhost:8001/app/ para utilizar la interfaz gráfica.

2. Acceso en red local: Si desea utilizar la aplicación desde un dispositivo 
   móvil u otra computadora conectada a la misma red Wi-Fi, utilice la 
   dirección IP local que se imprime en la consola (por ejemplo, 
   http://192.168.3.153:8001/app/).

3. Documentación de la API: Para probar los endpoints directamente o revisar 
   el esquema de la API, acceda a http://localhost:8001/docs.


================================================================================
NOTAS PARA DESARROLLO
================================================================================

- Rutas absolutas: El archivo server_programs/image_classification.py contiene 
  rutas absolutas (por ejemplo, en DEFAULT_MODEL_DIR_PATH y DEFAULT_IMAGE_PATH) 
  diseñadas para pruebas locales. Si se desea ejecutar ese script de forma 
  independiente en otra máquina, será necesario modificar dichas variables para 
  que apunten a las rutas correctas. El servidor principal (server_main.py) 
  calcula sus rutas de forma relativa y no requiere ajustes.

- Frontend: Los archivos estáticos del cliente se sirven directamente desde el 
  backend, por lo que no es necesario iniciar un servidor web separado (como 
  http.server).

- Entorno de ejecución: El proyecto fue verificado de manera exitosa en una 
  laptop con Windows 11 y Python 3.13.17 el 4 de diciembre de 2026.


================================================================================
NOTA SOBRE EL DESARROLLO
================================================================================
Para el desarrollo de este proyecto, la estructuración del código y la 
redacción de su documentación, se contó con el apoyo de herramientas de 
Inteligencia Artificial.