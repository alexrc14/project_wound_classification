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
# ARCHIVO:      server_recommendations.py
# FECHA:        04-DIC-2026

# =========================================================================
# DESCRIPCIÓN DEL PROGRAMA:
# =========================================================================
# Este programa define las estructuras de datos y las recomendaciones de
# cuidado asociadas a cada tipo de herida cutánea, así como la función que
# selecciona la recomendación adecuada a partir de la clase predicha por
# el modelo y su nivel de confianza.
#
# Las recomendaciones se estructuran mediante TypedDict para garantizar
# consistencia en las claves y tipos de datos. Adicionalmente, se definen
# recomendaciones por defecto para casos de baja confianza o clases no
# reconocidas.

# =========================================================================
# CÓMO USAR EL PROGRAMA:
# =========================================================================
# 1. COMO PAQUETE:
#   - Importar la función y las estructuras necesarias desde este módulo:
#       from server_recommendations import (
#           get_recommendation_payload,
#           RecommendationDetail,
#           WoundRecommendation,
#       )
#   - Invocar get_recommendation_payload() con la clase predicha y la
#     confianza obtenida del modelo para recuperar la etiqueta legible y
#     el payload de recomendación correspondiente.
#
# 2. ESTRUCTURAS DISPONIBLES:
#   - RecommendationDetail: Detalle de la recomendación (resumen, pasos de
#     cuidado, advertencias y señales de alerta).
#   - WoundRecommendation: Nivel de urgencia junto con el detalle de la
#     recomendación.
#   - RECOMMENDATIONS: Diccionario con las recomendaciones por tipo de herida.
#   - DEFAULT_RECOMMENDATION: Recomendación aplicada cuando la clase no
#     está registrada.
#   - LOW_CONFIDENCE_RECOMMENDATION: Recomendación aplicada cuando la
#     confianza del modelo es baja.

# =========================================================================
# ÍNDICE:
# =========================================================================
#   1. Estructuras de datos (TypedDict)
#   2. Recomendaciones por defecto
#   3. Diccionario de recomendaciones por tipo de herida
#   4. Función de selección de recomendación




# =========================================================================
# LIBRERÍAS:
# =========================================================================

from typing_extensions import TypedDict




# =========================================================================
# 1. ESTRUCTURAS DE DATOS (TYPEDDICT)
# =========================================================================

# ==== 1.1. DETALLE DE LA RECOMENDACIÓN ====

class RecommendationDetail(TypedDict):
    '''
    Estructura que describe el detalle de una recomendación de cuidado.

    Atributos:
        summary (str): Resumen descriptivo de la lesión o situación.
        care_steps (list[str]): Pasos de cuidado recomendados.
        avoid (list[str]): Acciones o sustancias que deben evitarse.
        warning_signs (list[str]): Señales de alerta que requieren atención médica.
    '''
    summary: str
    care_steps: list[str]
    avoid: list[str]
    warning_signs: list[str]


# ==== 1.2. RECOMENDACIÓN COMPLETA DE HERIDA ====

class WoundRecommendation(TypedDict):
    '''
    Estructura que agrupa el nivel de urgencia y el detalle de la
    recomendación asociada a una herida.

    Atributos:
        urgency_level (str): Nivel de urgencia (por ejemplo, 'baja',
                             'moderada' o 'alta').
        recommendation (RecommendationDetail): Detalle de la recomendación.
    '''
    urgency_level: str
    recommendation: RecommendationDetail




# =========================================================================
# 2. RECOMENDACIONES POR DEFECTO
# =========================================================================

# ==== 2.1. RECOMENDACIÓN POR DEFECTO ====

# Se define la recomendación aplicada cuando la clase predicha no se
# encuentra registrada en el diccionario de recomendaciones.
DEFAULT_RECOMMENDATION: WoundRecommendation = {
    "urgency_level": "moderada",
    "recommendation": {
        "summary": (
            "La clasificación requiere precaución o no tiene un protocolo específico asignado; "
            "se recomienda mantener higiene básica y buscar valoración médica."
        ),
        "care_steps": [
            "Lavar las manos con agua y jabón antes de acercarte a la zona.",
            "Limpiar suavemente los alrededores con agua limpia o solución salina sin irritar.",
            "Cubrir con una gasa estéril si existe exposición o humedad."
        ],
        "avoid": [
            "No aplicar sustancias irritantes ni manipular la lesión con objetos sin esterilizar."
        ],
        "warning_signs": [
            "Sangrado que no cede, dolor intenso, inflamación progresiva o fiebre.",
            "Cambios de coloración marcados, mal olor o secreción."
        ],
    },
}


# ==== 2.2. RECOMENDACIÓN PARA BAJA CONFIANZA ====

# Se define la recomendación aplicada cuando la confianza del modelo es
# menor al umbral mínimo establecido.
LOW_CONFIDENCE_RECOMMENDATION: WoundRecommendation = {
    "urgency_level": "baja",
    "recommendation": {
        "summary": (
            "La confianza del modelo es baja para emitir una etiqueta concluyente. "
            "Considera tomar otra fotografía con buena iluminación y enfoque nítido."
        ),
        "care_steps": [
            "Asegura buena luz natural o frontal sin sombras duras sobre la piel.",
            "Mantén la cámara a una distancia estable donde la lesión se vea clara.",
            "Si persiste la duda o hay molestia, consulta a un profesional de la salud."
        ],
        "avoid": [
            "No tomes la predicción de baja confianza como diagnóstico definitivo."
        ],
        "warning_signs": [
            "Signos de infección local, dolor fuerte o sangrado activo requieren atención médica."
        ],
    },
}




# =========================================================================
# 3. DICCIONARIO DE RECOMENDACIONES POR TIPO DE HERIDA
# =========================================================================

# Se asocia cada clase de herida con su nivel de urgencia y su
# recomendación de cuidado correspondiente.
RECOMMENDATIONS: dict[str, WoundRecommendation] = {
    "abrasions": {
        "urgency_level": "baja",
        "recommendation": {
            "summary": (
                "Lesión superficial de la capa externa de la piel (epidermis), frecuente por "
                "roces o caídas leves."
            ),
            "care_steps": [
                "Lavarte bien las manos antes de manipular la zona.",
                "Enjuagar suavemente con agua limpia o solución salina para retirar residuos.",
                "Colocar una gasa estéril o apósito limpio y cambiarlo si se moja o ensucia."
            ],
            "avoid": [
                "No tallar con cepillos o telas ásperas.",
                "No aplicar alcohol, yodo concentrado ni remedios caseros sin indicación."
            ],
            "warning_signs": [
                "Aumento de enrojecimiento, calor, dolor o pus alrededor de la herida.",
                "Sangrado persistente o si la lesión es extensa."
            ],
        },
    },
    "cut": {
        "urgency_level": "moderada",
        "recommendation": {
            "summary": (
                "Abertura en la piel provocada por un objeto afilado o impacto; su manejo depende "
                "de la profundidad y el sangrado."
            ),
            "care_steps": [
                "Aplicar presión suave y constante con una gasa limpia si hay sangrado leve.",
                "Limpiar con agua corriente limpia o solución salina una vez controlado el sangrado.",
                "Cubrir con gasa estéril y evaluar si requiere sutura o revisión médica."
            ],
            "avoid": [
                "No retirar objetos incrustados ni forzar la apertura de los bordes.",
                "No usar algodón deshilachado directamente sobre la herida abierta."
            ],
            "warning_signs": [
                "Sangrado abundante o que no se detiene tras varios minutos de presión.",
                "Bordes muy separados, lesión profunda, entumecimiento o pérdida de movilidad."
            ],
        },
    },
    "burns": {
        "urgency_level": "moderada",
        "recommendation": {
            "summary": (
                "Lesión térmica o por contacto que afecta la capa superficial de la piel, "
                "con enrojecimiento y molestia."
            ),
            "care_steps": [
                "Enfriar la zona con agua fresca corriente durante varios minutos.",
                "Retirar con cuidado anillos, relojes o ropa ajustada antes de que haya inflamación.",
                "Cubrir sin apretar con una gasa estéril no adhesiva."
            ],
            "avoid": [
                "No aplicar hielo directo, mantequilla, aceites, pastas ni cremas caseras.",
                "No reventar ampollas si llegan a formarse."
            ],
            "warning_signs": [
                "Ampollas grandes, piel blanquecina/carbonizada o dolor severo.",
                "Quemaduras en rostro, manos, pies, articulaciones o genitales."
            ],
        },
    },
    "bruises": {
        "urgency_level": "alta",
        "recommendation": {
            "summary": (
                "Es una acumulación de sangre fuera de los vasos sanguíneos que ocurre cuando pequeños vasos se rompen sin que haya una herida abierta en la piel"
            ),
            "care_steps": [
                "Aplicar frío envuelto en una tela durante 10 a 20 minutos en las primeras 24 a 48 horas.",
                "Elevar la zona por encima del nivel del corazón si es posible y guardando reposo.",
                "ras las primeras 48 horas, cuando ya pasó la fase inicial de inflamación, aplicar calor moderado puede favorecer la circulación."
            ],
            "avoid": [
                "No automedicarse con antibióticos tópicos o sistémicos sin prescripción.",
                "No ignorar cambios en el tamaño, exudado o dolor.",
                "No pinches ni intentes drenar el hematoma con agujas ni apliques presión brusca encima, ya que puedes provocar infecciones o más daño en el tejido."
            ],
            "warning_signs": [
                "Mal olor, secreción turbia o abundante, fiebre o enrojecimiento extendido.",
                "Empeoramiento rápido o presencia de condiciones como diabetes o mala circulación."
            ],
        },
    },
    "laceration": {
        "urgency_level": "alta",
        "recommendation": {
            "summary": (
                "Lesión abierta o llaga de evolución lenta que requiere seguimiento clínico "
                "para identificar su causa y prevenir complicaciones."
            ),
            "care_steps": [
                "Mantener la zona limpia con solución salina o agua limpia según indicación.",
                "Utilizar apósitos adecuados y evitar presión constante sobre el área.",
                "Programar valoración médica para un plan de curación y control."
            ],
            "avoid": [
                "No automedicarse con antibióticos tópicos o sistémicos sin prescripción.",
                "No ignorar cambios en el tamaño, exudado o dolor."
            ],
            "warning_signs": [
                "Mal olor, secreción turbia o abundante, fiebre o enrojecimiento extendido.",
                "Empeoramiento rápido o presencia de condiciones como diabetes o mala circulación."
            ],
        },
    },
}




# =========================================================================
# 4. FUNCIÓN DE SELECCIÓN DE RECOMENDACIÓN
# =========================================================================

# ==== 4.1. OBTENCIÓN DEL PAYLOAD DE RECOMENDACIÓN ====

def get_recommendation_payload(
    wound_type: str, confidence: float, min_confidence: float = 0.60
) -> tuple[str, WoundRecommendation]:
    '''
    Selecciona la recomendación adecuada a partir de la clase predicha y
    su nivel de confianza.

    Parámetros:
        wound_type (str): Nombre de la clase predicha por el modelo.
        confidence (float): Probabilidad asociada a la clase predicha.
        min_confidence (float): Umbral mínimo de confianza para considerar
                                concluyente la predicción (por defecto 0.60).

    Retorna:
        tuple[str, WoundRecommendation]: Etiqueta legible del resultado y
                                         el payload de recomendación asociado.
    '''
    # Se devuelve la recomendación de baja confianza si no se alcanza el umbral.
    if confidence < min_confidence:
        return ("Resultado no concluyente", LOW_CONFIDENCE_RECOMMENDATION)

    # Se busca la recomendación por clase; si no existe, se usa la de por defecto.
    entry = RECOMMENDATIONS.get(wound_type, DEFAULT_RECOMMENDATION)
    return (wound_type, entry)