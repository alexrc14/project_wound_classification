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
# ARCHIVO:      image_classification.py
# FECHA:        04-DIC-2026

# =========================================================================
# DESCRIPCIÓN DEL PROGRAMA:
# =========================================================================
# Este programa implementa un módulo de inferencia para la clasificación de
# imágenes de heridas cutáneas mediante un modelo de Deep Learning. Incluye
# funciones para cargar el modelo, cargar imágenes desde un archivo o
# directorio, aplicar la inferencia y visualizar los resultados.
#
# El programa puede utilizarse como una librería (importando sus funciones
# en otro programa) o ejecutarse directamente como script, en cuyo caso
# aplica el pipeline completo sobre las imágenes de una ruta configurada y
# muestra los resultados en consola y en una ventana emergente.

# =========================================================================
# CÓMO USAR EL PROGRAMA:
# =========================================================================
# 1. COMO LIBRERÍA:
#   - Importar las funciones necesarias desde este módulo:
#       from image_classification import (
#           load_model, load_image, classify_image,
#           show_results, run_inference
#       )
#   - Invocar las funciones en el orden deseado, o bien usar run_inference()
#     para ejecutar el pipeline completo (carga → clasificación → gráfica).
#
# 2. COMO SCRIPT:
#   - Verificar y ajustar la sección de ejecución directa al final del
#     archivo (ruta de imágenes y opción verbose).
#   - Ejecutar el archivo directamente:
#       python image_classification.py
#
# 3. NOTAS:
#   - Las variables de entorno de TensorFlow deben configurarse antes de
#     importar el módulo para que surtan efecto sobre la sesión.

# =========================================================================
# ÍNDICE:
# =========================================================================
#   1. Configuración por defecto
#   2. Capa personalizada del modelo
#   3. Funciones públicas
#       3.1. Carga del modelo
#       3.2. Carga de imágenes
#       3.3. Inferencia sobre imágenes
#       3.4. Visualización de resultados
#       3.5. Pipeline completo de inferencia
#   4. Ejecución directa como script




# =========================================================================
# LIBRERÍAS:
# =========================================================================

import os

# ⚠️ Estos deben configurarse ANTES de importar tensorflow.
# Si otro programa importa tensorflow primero, estas líneas no tendrán
# efecto sobre la sesión ya inicializada.
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt

tf.get_logger().setLevel('ERROR')




# =========================================================================
# 1. CONFIGURACIÓN POR DEFECTO
# =========================================================================

# Clases válidas del modelo, en el orden de salida de la red.
DEFAULT_CLASSES = ['abrasions', 'bruises', 'burns', 'cut']


DEFAULT_MODEL_NAME = 'modelo_D_mobilenetv3_ncp_v4.keras'

#DEFAULT_MODEL_DIR_PATH  = r'..\model\modelo_D_mobilenetv3_ncp_v4'
DEFAULT_MODEL_DIR_PATH = (
    r'C:\Users\alexr\OneDrive\Desktop\Alex\programs\tec\sistemas_basados_en_ia'
    r'\project_wound_classification\server'
    r'\model\modelo_D_mobilenetv3_ncp_v4'
)


#DEFAULT_IMAGE_PATH      = r'..\test_images'
DEFAULT_IMAGE_PATH = (
    r'C:\Users\alexr\OneDrive\Desktop\Alex\programs\tec\sistemas_basados_en_ia'
    r'\project_wound_classification\server'
    r'\test_images'
)




# =========================================================================
# 2. CAPA PERSONALIZADA DEL MODELO
# =========================================================================

# ==== 2.1. CAPA DENSA DISPERSA PARA DESERIALIZACIÓN ====

# Se registra la capa personalizada usada durante el entrenamiento para que
# Keras pueda reconstruir correctamente la arquitectura guardada.
@tf.keras.utils.register_keras_serializable()
class SparseNCPDense(tf.keras.layers.Dense):
    '''
    Capa densa personalizada que extiende tf.keras.layers.Dense para
    incluir parámetros de dispersión (sparsity) y semilla (seed). Se
    registra como serializable para permitir la carga del modelo.

    Parámetros:
        units (int): Número de neuronas de la capa.
        sparsity (float): Nivel de dispersión de la capa (por defecto 0.0).
        seed (int | None): Semilla para la inicialización (por defecto None).
        **kwargs: Argumentos adicionales heredados de tf.keras.layers.Dense.
    '''
    def __init__(self, units, sparsity=0.0, seed=None, **kwargs):
        # Se inicializa la clase base con el número de unidades.
        super(SparseNCPDense, self).__init__(units, **kwargs)
        self.sparsity = sparsity
        self.seed = seed

    # ==== 2.2. OBTENCIÓN DE LA CONFIGURACIÓN DE LA CAPA ====

    def get_config(self):
        '''
        Retorna la configuración de la capa para su serialización.

        Retorna:
            dict: Diccionario con la configuración base más los parámetros
                  personalizados (sparsity y seed).
        '''
        config = super(SparseNCPDense, self).get_config()
        config.update({
            "sparsity": self.sparsity,
            "seed": self.seed
        })
        return config




# =========================================================================
# 3. FUNCIONES PÚBLICAS
# =========================================================================

# ==== 3.1. CARGA DEL MODELO ====

def load_model(model_path=None, verbose=False):
    '''
    Carga el modelo Keras desde la ruta especificada. Si no se proporciona
    una ruta, se usa la ruta por defecto configurada en el módulo.

    Parámetros:
        model_path (str | None): Ruta completa al archivo .keras. Si es
                                 None, se usa DEFAULT_MODEL_DIR_PATH /
                                 DEFAULT_MODEL_NAME.
        verbose (bool): Si es True, imprime mensajes de progreso.

    Retorna:
        tf.keras.Model: Modelo de Keras cargado en memoria.

    Lanza:
        FileNotFoundError: Si el archivo del modelo no existe.
        Exception: Si ocurre un error durante la carga del modelo.
    '''
    # Se construye la ruta por defecto si no se proporciona una.
    if model_path is None:
        model_path = os.path.join(DEFAULT_MODEL_DIR_PATH, DEFAULT_MODEL_NAME)

    if verbose:
        print(f"\nBuscando modelo {os.path.basename(model_path)}...")

    # Se verifica que el archivo del modelo exista.
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f'Modelo no encontrado: {model_path}')

    if verbose:
        print(f'Ruta del modelo detectada: {model_path}')

    # Se carga el modelo. custom_objects relaciona la capa guardada con
    # la clase personalizada definida arriba.
    try:
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={"SparseNCPDense": SparseNCPDense}
        )
        if verbose:
            print('\nModelo cargado con éxito.', end='\n\n')
        return model
    except Exception as e:
        print(f'\n[ERROR] No se pudo cargar el modelo: {model_path}')
        print(f'Detalle del error: {e}')
        raise


# ==== 3.2. CARGA DE IMÁGENES ====

def load_image(image_path=None, verbose=False):
    '''
    Carga una imagen o todas las imágenes (en formatos soportados) de una
    ruta. La ruta puede ser un archivo o un directorio.

    Parámetros:
        image_path (str | None): Ruta a una imagen o a un directorio. Si es
                                 None, se usa el directorio actual.
        verbose (bool): Si es True, imprime los archivos encontrados.

    Retorna:
        tuple[list[str], list[np.ndarray]]: Lista de rutas válidas y lista
                                            de imágenes en formato RGB.
    '''
    accepted_formats = ('.png', '.jpg', '.jpeg', '.webp')

    if verbose:
        print('\nCargando imagen o imágenes...')

    if image_path is None:
        image_path = os.getcwd()

    list_images_paths = []

    try:
        if os.path.isfile(image_path):
            # Se valida que el archivo tenga un formato aceptado.
            if not image_path.lower().endswith(accepted_formats):
                raise ValueError('No se encontraron imágenes en ruta especificada.')
            if verbose:
                print('\n--- IMAGEN ENCONTRADA ---')
                print(os.path.basename(image_path))
            list_images_paths = [image_path]
        else:
            # Se listan los archivos del directorio y se filtran por formato.
            files = os.listdir(image_path)
            list_images_paths = [
                os.path.join(image_path, f)
                for f in files if f.lower().endswith(accepted_formats)
            ]
            if not list_images_paths:
                raise ValueError('No se encontraron imágenes en ruta especificada.')
            if verbose:
                print('\n--- IMÁGENES ENCONTRADAS ---')
                for i, img in enumerate(sorted(list_images_paths)):
                    print(f'{i+1}. {os.path.basename(img)}')
    except Exception as e:
        print(f'Error de acceso: {e}')
        return [], []

    list_loaded_images = []
    paths_idx_to_remove = []

    for i, img_path in enumerate(list_images_paths):
        # Se lee cada imagen con OpenCV en formato BGR.
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            if verbose:
                print(f'OpenCV no pudo leer el archivo: {img_path}')
            # Se marca el índice para eliminarlo de la lista de rutas.
            paths_idx_to_remove.append(i)
            continue
        # Se convierte de BGR a RGB para consistencia con el modelo.
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        list_loaded_images.append(img_rgb)

    # Se eliminan las rutas de imágenes que no pudieron leerse.
    for i in reversed(paths_idx_to_remove):
        list_images_paths.pop(i)

    return list_images_paths, list_loaded_images


# ==== 3.3. INFERENCIA SOBRE IMÁGENES ====

def classify_image(model, image_list, classes=None, verbose=False):
    '''
    Aplica inferencia del modelo sobre cada imagen de la lista y recolecta
    los resultados.

    Parámetros:
        model (tf.keras.Model): Modelo de Keras cargado en memoria.
        image_list (list[np.ndarray]): Lista de imágenes en formato RGB.
        classes (list[str] | None): Nombres de las clases en el orden de
                                    salida del modelo. Si es None, se usan
                                    DEFAULT_CLASSES.
        verbose (bool): Parámetro conservado por compatibilidad (no usado).

    Retorna:
        list[dict]: Lista de diccionarios, uno por imagen, con las claves:
                    - 'predictions' (list[tuple[int, float]]): Probabilidades
                      por clase como tuplas (índice, probabilidad).
                    - 'predicted_class' (tuple[str, float]): Clase predicha
                      y su probabilidad.
    '''
    if classes is None:
        classes = DEFAULT_CLASSES

    results = []

    for img in image_list:
        # Se redimensiona la imagen al tamaño esperado por el modelo.
        img_resized = cv2.resize(img, (224, 224))
        # Nota: se corrige el divisor a 255.0 (originalmente 225.0)
        # Se normalizan los valores de píxel al rango [0, 1].
        img_normalized = img_resized.astype(np.float32) / 255.0
        # Se añade la dimensión de lote (batch).
        input_tensor = np.expand_dims(img_normalized, axis=0)

        # Se ejecuta la predicción y se obtienen las probabilidades por clase.
        prediction_probabilities = model.predict(input_tensor, verbose=0)[0]

        # Se selecciona la clase con mayor probabilidad.
        predicted_class_index = int(np.argmax(prediction_probabilities))
        predicted_class_probability = float(prediction_probabilities[predicted_class_index])

        result = {
            'predictions': [
                (c, float(p)) for c, p in enumerate(prediction_probabilities)
            ],
            'predicted_class': (
                classes[predicted_class_index]
                if predicted_class_index < len(classes)
                else f'class_{predicted_class_index}',
                predicted_class_probability
            )
        }
        results.append(result)

    return results


# ==== 3.4. VISUALIZACIÓN DE RESULTADOS ====

def show_results(results, image_path_list, image_list,
                 classes=None, verbose=False):
    '''
    Muestra las imágenes clasificadas junto con su predicción y las
    probabilidades por clase en una ventana emergente de matplotlib. La
    cuadrícula se ajusta automáticamente al número de imágenes.

    Parámetros:
        results (list[dict]): Resultados devueltos por classify_image().
        image_path_list (list[str]): Rutas de las imágenes procesadas.
        image_list (list[np.ndarray]): Imágenes en formato RGB.
        classes (list[str] | None): Nombres de las clases. Si es None, se
                                    usan DEFAULT_CLASSES.
        verbose (bool): Parámetro conservado por compatibilidad (no usado).

    Retorna:
        None
    '''
    if classes is None:
        classes = DEFAULT_CLASSES

    n = len(image_list)
    if n == 0:
        return

    # Se calcula el número de filas y columnas de la cuadrícula.
    n_cols = min(3, n)
    n_rows = (n + n_cols - 1) // n_cols

    plt.figure(figsize=(5 * n_cols, 5 * n_rows))

    for i, img in enumerate(image_list):
        plt.subplot(n_rows, n_cols, i + 1)
        plt.imshow(img)

        # Se construye el texto con las probabilidades por clase.
        details = '\n'.join([
            f'{classes[c_idx] if c_idx < len(classes) else f"clase_{c_idx}"}: {p*100:.1f}%'
            for c_idx, p in results[i]['predictions']
        ])

        # Se construye el título con el nombre del archivo y la predicción.
        cls_name, cls_prob = results[i]['predicted_class']
        plt.title(
            f'Archivo: {os.path.basename(image_path_list[i])}\n'
            f'PREDICCIÓN: {cls_name.upper()} ({cls_prob*100:.2f}%)',
            fontsize=11, fontweight='bold', color='darkblue'
        )
        plt.xlabel(details, fontsize=9, color='gray')
        plt.xticks([])
        plt.yticks([])

    plt.tight_layout()
    plt.show()


# ==== 3.5. PIPELINE COMPLETO DE INFERENCIA ====

def run_inference(image_path=None, model_path=None, classes=None,
                  verbose=False, plot=False):
    '''
    Ejecuta el pipeline completo: carga del modelo, carga de imágenes,
    clasificación y (opcionalmente) graficación de resultados.

    Parámetros:
        image_path (str | None): Ruta a una imagen o directorio. Si es
                                 None, se usa el directorio actual.
        model_path (str | None): Ruta al archivo del modelo. Si es None,
                                 se usa la ruta por defecto.
        classes (list[str] | None): Nombres de las clases. Si es None, se
                                    usan DEFAULT_CLASSES.
        verbose (bool): Si es True, imprime mensajes de progreso.
        plot (bool): Si es True, muestra los resultados con matplotlib.

    Retorna:
        tuple[list[str], list[dict]]: Rutas de las imágenes procesadas y
                                      resultados de clasificación.
    '''
    if classes is None:
        classes = DEFAULT_CLASSES

    # Se ejecuta cada etapa del pipeline en orden.
    model = load_model(model_path, verbose=verbose)
    image_path_list, image_list = load_image(image_path, verbose=verbose)
    results = classify_image(model, image_list, classes=classes, verbose=verbose)

    # Se grafican los resultados solo si se solicita y hay resultados.
    if plot and results:
        show_results(results, image_path_list, image_list,
                     classes=classes, verbose=verbose)

    return image_path_list, results




# =========================================================================
# 4. EJECUCIÓN DIRECTA COMO SCRIPT
# =========================================================================

# ==== 4.1. PUNTO DE ENTRADA DEL SCRIPT ====

if __name__ == '__main__':
    # Se define la ruta de las imágenes a procesar y la opción verbose.
    IMAGE_PATH  = (
        r'C:\Users\alexr\OneDrive\Desktop\Alex\programs\tec\sistemas_basados_en_ia\project_wound_classification\server\test_images'
    )
    VERBOSE = True

    # Se ejecuta el pipeline completo con graficación de resultados.
    paths, results = run_inference(
        image_path=IMAGE_PATH,
        verbose=VERBOSE,
        plot=True,
    )

    # Se imprime en consola la clase predicha y su probabilidad por imagen.
    for path, r in zip(paths, results):
        cls, prob = r['predicted_class']
        print(f'{os.path.basename(path)} -> {cls} ({prob*100:.2f}%)')