#!/usr/bin/env python3
"""Reproducible dataset builder for UnderstandingEmail (AHCT Red Group).

Builds:
1. data/letter_test_set.json  (27 real public Spanish documents: 16 Andalusian
   colorectal screening model letters + 11 BOE Section 5B official notices, PII-free)
2. data/stress_test_set.json  (10 harder-condition items: Catalan R4, .eml email,
   noisy OCR, and synthetic Ley 39/2015 multi-date letters flagged is_synthetic=True)
3. data/sample_inputs/        (ready-to-test .txt, .eml, and .pdf sample files)
4. Optional (--download-external): caches ClaraMed, SomosNLP lenguaje-claro,
   LengClaro2023, and ClearSim (if HF_TOKEN is set), creating
   data/simplification_benchmark.json with source-document grouped splits.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import requests
from pypdf import PdfReader

CODE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = CODE_ROOT / "data"
RAW_CACHE_DIR = DATA_DIR / "raw_cache"
EXTERNAL_DIR = DATA_DIR / "external"
SAMPLE_DIR = DATA_DIR / "sample_inputs"

ANDALUCIA_PDF_URL = (
    "https://www.juntadeandalucia.es/export/drupaljda/InformeGeneralCCR2018_Anexos_v1.pdf"
)

# 16 model letters appear on PDF pages 7..22 (0-indexed 6..21)
HEALTH_LETTER_SPECS: list[dict[str, Any]] = [
    {
        "id": "health_01",
        "page_index": 6,
        "title": "01 Carta de presentación del programa y primera invitación",
        "gold_topic": "Invitación para participar de forma voluntaria en el programa de detección precoz de cáncer de colon y recto.",
        "gold_has_action": True,
        "gold_action": "Anotar su teléfono al pie de la carta y enviarla en el sobre prepagado si desea participar.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "Si usted está de acuerdo con participar en el programa de forma voluntaria solo tiene que anotar al pie de esta carta su número de teléfono y enviarla por correo postal en el sobre con franqueo en destino que se adjunta*.",
        "notes": "Contains age '50 años' and '365 días del año' — common regex false alarms.",
    },
    {
        "id": "health_02",
        "page_index": 7,
        "title": "02 Carta de envío de material e instrucciones para la recogida de muestra",
        "gold_topic": "Envío del kit e instrucciones para recoger una muestra de heces.",
        "gold_has_action": True,
        "gold_action": "Leer el folleto, recoger la muestra de heces con el tubo y entregarla en el centro de salud (preferiblemente de lunes a jueves).",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "como máximo tres días en la nevera si no se entrega inmediatamente",
        "gold_source_sentence": "Si no puede llevar la muestra al centro de salud inmediatamente después de recogerla, puede conservar el tubo en la nevera (como máximo tres días).",
        "notes": "Relative storage deadline: como máximo tres días.",
    },
    {
        "id": "health_03",
        "page_index": 8,
        "title": "03 Carta de re-invitación para los casos que no envían el sobre de participación",
        "gold_topic": "Recordatorio para participar en el programa de detección precoz de cáncer de colon.",
        "gold_has_action": True,
        "gold_action": "Anotar su teléfono al pie de la carta y enviarla por correo si desea participar.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "Si usted está de acuerdo con participar en el programa de forma voluntaria solo tiene que anotar al pie de esta carta su número de teléfono y enviarla por correo postal en el sobre con franqueo en destino que se adjunta*.",
        "notes": "Mentions age '50 años' (not a deadline).",
    },
    {
        "id": "health_04",
        "page_index": 9,
        "title": "04 Carta de re-invitación sin entrega de muestra",
        "gold_topic": "Aviso de que todavía no han recibido su muestra de heces.",
        "gold_has_action": True,
        "gold_action": "Llevar la muestra al centro de salud o devolver esta carta con su teléfono si perdió o estropeó el material.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "Le recordamos que aún está a tiempo de participar, llevando la muestra a su centro de salud.",
        "notes": "No numeric deadline.",
    },
    {
        "id": "health_05",
        "page_index": 10,
        "title": "05 Carta de comunicación de resultado negativo de prueba de SOH",
        "gold_topic": "Resultado normal (negativo) de la prueba de sangre oculta en heces.",
        "gold_has_action": False,
        "gold_action": "No debe hacer nada ahora; acudir al médico solo si nota síntomas antes de la próxima prueba.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "cada dos años (le volverán a contactar dentro de dos años)",
        "gold_source_sentence": "En este Programa, se recomienda repetir la prueba cada dos años hasta cumplir los 69 años.",
        "notes": "Relative follow-up interval ('cada dos años' / 'dentro de dos años'); also mentions age '69 años'.",
    },
    {
        "id": "health_06",
        "page_index": 11,
        "title": "06 Carta de repetición de prueba de SOH",
        "gold_topic": "La muestra anterior no se pudo analizar y le envían un nuevo kit para repetir la prueba.",
        "gold_has_action": True,
        "gold_action": "Recoger una nueva muestra de heces siguiendo el folleto y llevarla al centro de salud.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "como máximo tres días en la nevera si no se entrega inmediatamente",
        "gold_source_sentence": "Si no puede llevar la muestra al centro de salud inmediatamente después de recogerla, puede conservar el tubo en la nevera (como máximo tres días).",
        "notes": "Relative storage deadline: como máximo tres días.",
    },
    {
        "id": "health_07",
        "page_index": 12,
        "title": "07 Carta de resultado positivo de SOH (sin cobertura por el SSPA)",
        "gold_topic": "Resultado positivo en la prueba de heces; necesita una colonoscopia de valoración.",
        "gold_has_action": True,
        "gold_action": "Llevar esta carta al médico de su compañía aseguradora para que le indique los pasos para hacer una colonoscopia.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "Por ello, es muy importante que lleve esta carta al médico/a de su compañía aseguradora, para que le explique los pasos a seguir.",
        "notes": "Important action but no numeric deadline or urgency phrase.",
    },
    {
        "id": "health_08",
        "page_index": 13,
        "title": "08 Carta de resultado positivo de SOH (con cobertura por el SSPA)",
        "gold_topic": "Resultado positivo en la prueba de heces; necesita más exploraciones.",
        "gold_has_action": True,
        "gold_action": "Llamar a Salud Responde (955 54 50 60) para pedir cita con enfermería de su centro de salud.",
        "gold_has_deadline": False,
        "gold_deadline_type": "soft_urgency",
        "gold_deadline": "cuanto antes (sin fecha fija)",
        "gold_source_sentence": "Por ello, es muy importante que cuanto antes pida cita con el/la enfermero/a de su centro de salud que está encargado/a del Programa de Detección Precoz de Cáncer de Colon y Recto.",
        "notes": "Soft urgency ('cuanto antes'); counted among non-numeric-deadline letters in Report 1.",
    },
    {
        "id": "health_09",
        "page_index": 14,
        "title": "09 Carta recordatorio de prueba positiva sin acudir a colonoscopia",
        "gold_topic": "Recordatorio porque faltó a su cita de colonoscopia en el hospital.",
        "gold_has_action": True,
        "gold_action": "Pedir cita en su centro de salud con enfermería y llevar esta carta para que le den nueva cita en el hospital.",
        "gold_has_deadline": False,
        "gold_deadline_type": "soft_urgency",
        "gold_deadline": "cuanto antes (sin fecha fija)",
        "gold_source_sentence": "Por las repercusiones para su salud y los beneficios del diagnóstico precoz, le aconsejamos que cuanto antes pida cita en su centro de salud con el/la enfermero/a responsable del Programa de Detección Precoz de Cáncer de Colon y Recto.",
        "notes": "Soft urgency ('cuanto antes').",
    },
    {
        "id": "health_10",
        "page_index": 15,
        "title": "10 Carta de colonoscopia negativa y aviso de nueva cita en 10 años",
        "gold_topic": "Resultado normal (negativo) de su colonoscopia reciente.",
        "gold_has_action": False,
        "gold_action": "No debe hacer nada ahora; acudir al médico solo si nota síntomas antes de la próxima prueba.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "a los diez años (le contactarán dentro de diez años)",
        "gold_source_sentence": "En este Programa, cuando una colonoscopia es normal, se recomienda el próximo análisis de sangre oculta en heces a los diez años.",
        "notes": "Relative follow-up interval: a los diez años / dentro de diez años.",
    },
    {
        "id": "health_11",
        "page_index": 16,
        "title": "11 Carta de colonoscopia con hallazgo ABR y aviso en 5 años",
        "gold_topic": "Le extirparon pólipos benignos de bajo riesgo en la colonoscopia.",
        "gold_has_action": False,
        "gold_action": "Esperar a que el programa le contacte en 5 años, o consultar al médico si tiene síntomas abdominales.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "dentro de 5 años (seguimiento con prueba de heces)",
        "gold_source_sentence": "Según las recomendaciones actuales,* el seguimiento adecuado en su caso es una prueba de sangre oculta en heces dentro de 5 años",
        "notes": "Relative follow-up period: dentro de 5 años.",
    },
    {
        "id": "health_12",
        "page_index": 17,
        "title": "12 Carta de colonoscopia con hallazgo ARM",
        "gold_topic": "Le extirparon pólipos benignos de riesgo medio en la colonoscopia.",
        "gold_has_action": True,
        "gold_action": "Acudir con esta carta a la consulta de su médico de familia para organizar la siguiente colonoscopia.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "dentro de 3 años (nueva colonoscopia)",
        "gold_source_sentence": "Según las recomendaciones actuales,*el seguimiento adecuado en su caso es una nueva colonoscopia dentro de 3 años.",
        "notes": "Relative follow-up period: dentro de 3 años.",
    },
    {
        "id": "health_13",
        "page_index": 18,
        "title": "13 Carta de salida del programa por edad y prueba SOH negativa",
        "gold_topic": "Su prueba de heces es normal y finaliza su participación en el programa por superar los 69 años.",
        "gold_has_action": False,
        "gold_action": "No debe hacer nada ahora; acudir al médico solo si aparecen síntomas.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "Al superar usted los 69 años en el momento en que estaría indicada la próxima prueba (dentro de dos años), le comunicamos que ha finalizado el control preventivo que se considera necesario.",
        "notes": "Key Tech Report 1 trap: mentions '(dentro de dos años)' for a cancelled test because person leaves programme.",
    },
    {
        "id": "health_14",
        "page_index": 19,
        "title": "14 Carta de salida del programa por edad y colonoscopia negativa",
        "gold_topic": "Su colonoscopia es normal y finaliza su participación en el programa por superar los 69 años.",
        "gold_has_action": False,
        "gold_action": "No debe hacer nada ahora; acudir al médico solo si aparecen síntomas.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "Al superar usted los 69 años en el momento en que estaría indicada la próxima prueba (dentro de diez años), le comunicamos que ha finalizado el control preventivo que se considera necesario.",
        "notes": "Key Tech Report 1 trap: mentions '(dentro de diez años)' for a cancelled test because person leaves programme.",
    },
    {
        "id": "health_15",
        "page_index": 20,
        "title": "15 Carta de salida del programa por edad y resultado ABR",
        "gold_topic": "Le extirparon pólipos de bajo riesgo y, por superar los 69 años, el seguimiento pasa a su médico de familia.",
        "gold_has_action": True,
        "gold_action": "Acudir a su médico de familia para el control (o antes si aparecen síntomas abdominales).",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "a los cinco años de este resultado",
        "gold_source_sentence": "En el estudio realizado dentro del Programa Andaluz de Detección Precoz de Cáncer Colorrectal, le ha sido extirpado adenoma/s, que tras ser analizados se han catalogado como de bajo riesgo, por lo que le correspondería repetir la prueba de sangre oculta en heces a los cinco años de este resultado.",
        "notes": "Counted among the 7 relative deadlines in Tech Report 1.",
    },
    {
        "id": "health_16",
        "page_index": 21,
        "title": "16 Carta invitación sucesiva",
        "gold_topic": "Nueva invitación para seguir participando en el programa de detección precoz de cáncer de colon.",
        "gold_has_action": True,
        "gold_action": "Anotar su teléfono al pie de la carta y enviarla por correo postal si desea continuar en el programa.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "Si usted está de acuerdo en continuar participando en el programa de forma voluntaria solo tiene que anotar al pie de esta carta su número de teléfono y enviarla por correo postal en el sobre con franqueo en destino que se adjunta*.",
        "notes": "No deadline; mentions age range '50-69 años'.",
    },
]

BOE_SPECS: list[dict[str, Any]] = [
    {
        "id": "admin_01_boe_2012_11817",
        "boe_id": "BOE-B-2012-11817",
        "in_report1_17": True,
        "max_paras": 3,
        "title": "BOE-B-2012-11817 Telecomunicaciones: notificación de trámite de subsanación",
        "gold_topic": "Requerimiento de Telecomunicaciones para completar o corregir documentos de una reclamación.",
        "gold_has_action": True,
        "gold_action": "Presentar los documentos que faltan o corregir los errores de su solicitud ante Telecomunicaciones.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "en un plazo de diez días",
        "gold_source_sentence": "Por el presente anuncio, en cumplimiento de lo dispuesto en el artículo 59.5 de la Ley 30/1992, de 26 de noviembre, de Régimen Jurídico de las Administraciones Públicas y del Procedimiento Administrativo Común, se notifica a los reclamantes que aparecen en la tabla que se recoge a continuación, por desconocerse su domicilio actual, para que, en un plazo de diez días subsanen la falta o acompañen los documentos preceptivos en relación con los expedientes iniciados ante este órgano, con indicación de que, si así no lo hicieran, se les tendrá por desistidos de su petición, previa resolución que deberá ser dictada en los términos previstos en el artículo 42 de la Ley 30/92, de 26 de noviembre, de Régimen Jurídico de las Administraciones Públicas y del Procedimiento Administrativo Común.",
        "notes": "From Report 1: 10 días to act vs 1 mes / 2 meses optional appeal.",
    },
    {
        "id": "admin_02_boe_2012_11808",
        "boe_id": "BOE-B-2012-11808",
        "in_report1_17": False,
        "max_paras": 7,
        "title": "BOE-B-2012-11808 INVIED: liquidación de deuda en período voluntario",
        "gold_topic": "Reclamación de una deuda de 363,28 euros por impago de uso de vivienda.",
        "gold_has_action": True,
        "gold_action": "Ingresar 363,28 euros en la cuenta del BBVA indicada poniendo su nombre y DNI.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "hasta el día 20 del mes siguiente (si se publica del 1 al 15/16) o hasta el día 5 del segundo mes siguiente (si se publica del 16 al fin de mes)",
        "gold_source_sentence": "a) Si la publicación del anuncio se realiza entre los días 1 y 16 del mes, desde dicha fecha hasta el día 20 del mes posterior o el inmediato hábil siguiente. b) Si la publicación se realiza entre los días 16 y último del mes, desde esa fecha hasta el día 5 del segundo mes posterior o el inmediato hábil siguiente.",
        "notes": "Art. 62 Ley General Tributaria split voluntary payment rule.",
    },
    {
        "id": "admin_03_boe_2012_11816",
        "boe_id": "BOE-B-2012-11816",
        "in_report1_17": False,
        "max_paras": 3,
        "title": "BOE-B-2012-11816 Telecomunicaciones: notificación de resolución final",
        "gold_topic": "Aviso de que Telecomunicaciones ya ha dictado resolución final sobre su expediente.",
        "gold_has_action": False,
        "gold_action": "No tiene obligación obligatoria; si no está de acuerdo, puede presentar recurso opcional.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "Por el presente anuncio, en cumplimiento de lo dispuesto en el artículo 59.5 de la Ley 30/1992, de 26 de noviembre, de Régimen Jurídico de las Administraciones Públicas y del Procedimiento Administrativo Común, se notifica a los reclamantes que aparecen en la tabla que se recoge a continuación, por desconocerse su domicilio actual, que el Secretario de Estado de Telecomunicaciones y para la Sociedad de la Información ha dictado la correspondiente resolución que pone fin a cada uno de los expedientes de reclamación también reflejados en dicha tabla.",
        "notes": "Final resolution: contains optional 1 mes / 2 meses appeal info, no mandatory citizen action.",
    },
    {
        "id": "admin_04_boe_2012_11820",
        "boe_id": "BOE-B-2012-11820",
        "in_report1_17": False,
        "max_paras": 1,
        "title": "BOE-B-2012-11820 Confederación Hidrográfica Guadalquivir: propuesta sancionadora",
        "gold_topic": "Propuesta de resolución en un expediente sancionador de aguas.",
        "gold_has_action": True,
        "gold_action": "Acudir al Servicio de Sanciones en Córdoba para ver el expediente y presentar alegaciones.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "en el plazo de quince días",
        "gold_source_sentence": "No habiéndose podido practicar la notificación de la propuesta de resolución, relativa al expediente sancionador que abajo se relaciona, se hace público el presente anuncio, de conformidad con lo previsto en el artículo 59.5 de la Ley de Régimen Jurídico de las Administraciones Públicas y del Procedimiento Administrativo Común, a fin de que en el plazo de quince días, los interesados puedan comparecer en el Servicio de Sanciones de la Confederación Hidrográfica del Guadalquivir, sita en Avda. del Brillante, n.º 57, de Córdoba, para tener conocimiento del contenido del expediente y, en su caso, formular las alegaciones o interponer los recursos procedentes.",
        "notes": "Relative 15-day period.",
    },
    {
        "id": "admin_05_boe_2012_11824",
        "boe_id": "BOE-B-2012-11824",
        "in_report1_17": False,
        "max_paras": 6,
        "title": "BOE-B-2012-11824 Costas (Cantabria): ampliación de plazo y trámite de audiencia",
        "gold_topic": "Se amplía el plazo del expediente de deslinde de costas y se abre período para presentar documentos.",
        "gold_has_action": True,
        "gold_action": "Examinar el expediente y presentar por escrito los documentos o pruebas que estime convenientes.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "un plazo de quince días",
        "gold_source_sentence": "Por otra parte, en aplicación del artículo 84 de la Ley de Régimen Jurídico de las Administraciones Públicas y del Procedimiento Administrativo Común, se concede un plazo de quince días para que los interesados puedan examinar el expediente y presentar, también dentro de este mismo plazo, los escritos, documentos y pruebas que estime conveniente.",
        "notes": "Trap: 'doce (12) meses' is the administration's extension, while 'quince días' is the citizen deadline.",
    },
    {
        "id": "admin_06_boe_2023_33747",
        "boe_id": "BOE-B-2023-33747",
        "in_report1_17": False,
        "max_paras": 6,
        "title": "BOE-B-2023-33747 Diputación de Lugo: levantamiento de actas previas a expropiación",
        "gold_topic": "Convocatoria para el levantamiento de actas previas de ocupación por una obra en Lugo.",
        "gold_has_action": True,
        "gold_action": "Acudir al Concello de Castroverde con los documentos que acrediten la propiedad (o enviar escrito para corregir errores antes del acto).",
        "gold_has_deadline": True,
        "gold_deadline_type": "hard_date",
        "gold_deadline": "el día 27/11/2023 a las 11:00 horas",
        "gold_source_sentence": "En cumplimiento y ejecución del citado acuerdo, se anuncia el levantamiento de las Actas Previas a la ocupación, al que se refiere el apartado 2º del artículo 52 de la LEF, que tendrá lugar el día 27/11/2023 a las 11:00 horas, en la Casa del Concello de Castroverde, sin prejuicio de que el equipo técnico se traslade, en caso de estimarse oportuno por los comparecientes, al terreno objeto de expropiación.",
        "notes": "Explicit hard calendar date and time.",
    },
    {
        "id": "admin_07_boe_2024_21744",
        "boe_id": "BOE-B-2024-21744",
        "in_report1_17": False,
        "max_paras": 7,
        "title": "BOE-B-2024-21744 Autoridad Portuaria de Tarragona: otorgamiento de concesión",
        "gold_topic": "Aviso público informando de que se ha concedido la ocupación de un local en el puerto de Tarragona.",
        "gold_has_action": False,
        "gold_action": "No requiere ninguna acción; es un anuncio informativo para conocimiento general.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "Lo que se hace público para general conocimiento, de conformidad con lo previsto en el artículo 85.7 del Texto Refundido de la Ley de Puertos del Estado y de la Marina Mercante.",
        "notes": "Trap: contains dates '3 de marzo de 2025 hasta el 2 de marzo de 2030' (concession validity, not an action deadline).",
    },
    {
        "id": "admin_08_boe_2024_21745",
        "boe_id": "BOE-B-2024-21745",
        "in_report1_17": False,
        "max_paras": 6,
        "title": "BOE-B-2024-21745 ADIF: información pública de expropiación ferroviaria",
        "gold_topic": "Apertura de información pública por expropiaciones ferroviarias para presentar alegaciones.",
        "gold_has_action": True,
        "gold_action": "Consultar la relación de bienes afectados y presentar alegaciones por escrito si corresponde.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "plazo de 15 (quince) días hábiles",
        "gold_source_sentence": "En su virtud, esta Dirección General del Sector Ferroviario ha resuelto abrir información pública durante un plazo de 15 (quince) días hábiles, contados en la forma dispuesta en el artículo 17 del Reglamento de 26 de abril de 1957, para que los titulares de los bienes y derechos afectados y todas las demás personas o entidades interesadas, puedan formular por escrito ante este Departamento las alegaciones que consideren oportunas, de acuerdo con lo previsto en la Ley de Expropiación Forzosa y en el artículo 56 de su Reglamento de desarrollo.",
        "notes": "Relative 15 working days deadline.",
    },
    {
        "id": "admin_09_boe_2024_21750",
        "boe_id": "BOE-B-2024-21750",
        "in_report1_17": False,
        "max_paras": 8,
        "title": "BOE-B-2024-21750 Regadíos Canal de Bardenas: citación para actas previas",
        "gold_topic": "Convocatoria a propietarios afectados por obras de regadío en Zaragoza para actas previas de ocupación.",
        "gold_has_action": True,
        "gold_action": "Comparecer en el Ayuntamiento correspondiente según su localidad (o presentar alegaciones para corregir errores hasta ese día).",
        "gold_has_deadline": True,
        "gold_deadline_type": "hard_date",
        "gold_deadline": "1 de julio de 2024 (Biota), 2 al 10 de julio de 2024 (Ejea de los Caballeros), 11 de julio de 2024 (Sádaba)",
        "gold_source_sentence": "Al mismo tiempo, y en aplicación del artículo 52 de la Ley de Expropiación Forzosa, esta Dirección General ha resuelto convocar a los propietarios de los bienes y derechos afectados para que comparezcan en el Ayuntamiento de Biota (Zaragoza) el día 1 de julio de 2024, en horario de tarde, y en el Ayuntamiento de Ejea de los Caballeros (Zaragoza), los día 2, 3, 4, 8, 9 y 10 de julio de 2024, en horario de mañana y tarde, y en el Ayuntamiento de Sadaba (Zaragoza) el día 11 de julio de 2024, en horario de mañana, o bien en las dependencias que a tal efecto designen dichos Ayuntamientos, al objeto de proceder al preceptivo levantamiento de Actas Previas a la Ocupación y, si procediera, las de ocupación definitiva, con desplazamiento a la finca afectada para la toma de datos, si se considerase preciso.",
        "notes": "Hard calendar dates in July 2024.",
    },
    {
        "id": "admin_10_boe_2024_21760",
        "boe_id": "BOE-B-2024-21760",
        "in_report1_17": False,
        "max_paras": 3,
        "title": "BOE-B-2024-21760 Confederación Hidrográfica Júcar: concesión favorable",
        "gold_topic": "Resolución favorable autorizando una concesión de aguas subterráneas en Cuenca.",
        "gold_has_action": False,
        "gold_action": "No requiere ninguna acción; la solicitud ha sido aprobada favorablemente.",
        "gold_has_deadline": False,
        "gold_deadline_type": "none",
        "gold_deadline": "none",
        "gold_source_sentence": "En el expediente instado por la entidad AGRÍCOLAS ALEAGRO, S.L., sobre concesión de aguas subterráneas para usos de escasa importancia mediante un sondeo sito en la partida \"Casa del Moro\" en el término municipal de El Peral (Cuenca), con un volumen máximo anual de 10.000 m³/año para el uso agropecuario: riego de 6,66 ha de viña, y un caudal máximo instantáneo de 10 l/s, se ha resuelto favorablemente con arreglo a las condiciones impuestas por esta Confederación Hidrográfica del Júcar, autorizando dicha legalización en el expediente de referencia 2017CP0229.",
        "notes": "Informational approval with zero deadline.",
    },
    {
        "id": "admin_11_boe_2025_4596",
        "boe_id": "BOE-B-2025-4596",
        "in_report1_17": False,
        "max_paras": 6,
        "title": "BOE-B-2025-4596 ADIF: subsanación de errores en información pública",
        "gold_topic": "Período de información pública para corregir errores o presentar alegaciones sobre fincas afectadas por obras ferroviarias.",
        "gold_has_action": True,
        "gold_action": "Presentar escrito dirigido a ADIF si necesita rectificar datos o formular alegaciones.",
        "gold_has_deadline": True,
        "gold_deadline_type": "relative_period",
        "gold_deadline": "quince días hábiles a partir del día siguiente a la publicación",
        "gold_source_sentence": "En cumplimiento de los artículos 18 y 19.1 de la Ley de Expropiación Forzosa de 16 de diciembre de 1954 y artículos concordantes de su Reglamento (decreto de 26 de abril de 1957) se abre un período de información pública de quince días hábiles, a partir del día siguiente al de la publicación de este anuncio, sobre la relación de bienes y derechos afectados por la ejecución de las obras definidas en el proyecto de referencia, con el objeto de que cualquier persona pueda aportar por escrito los datos oportunos para rectificar posibles errores de la relación que se publica en este anuncio u oponerse, por razones de fondo o forma, a la necesidad de ocupación.",
        "notes": "Relative 15 working days period.",
    },
]


def _download_file(url: str, dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=(15, 180)) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=131072):
                        if chunk:
                            fh.write(chunk)
            tmp_path.replace(dest)
            return
        except Exception as exc:
            last_exc = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                print(f"  Retry {attempt}/{retries} for {url}: {exc}")
    raise RuntimeError(f"Failed to download {url}: {last_exc}") from last_exc


def _clean_andalucia_page(raw_text: str) -> str:
    """Remove PDF page running headers while preserving the letter text."""
    lines = [line.rstrip() for line in raw_text.splitlines()]
    cleaned: list[str] = []
    for line in lines:
        stripped = line.strip()
        if re.match(
            r"^\d+\s+Actualizaci[oó]n del cribado de c[aá]ncer colorrectal en Andaluc[ií]a\.\s*Anexos\s*$",
            stripped,
        ):
            continue
        cleaned.append(stripped)
    text = "\n".join(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _sanitize_pii(text: str) -> str:
    """Redact individual person names and DNI/NIE identifiers from public notices."""
    # Remove named natural persons after D./Dña./don/doña or signature lines
    patterns = [
        (
            r"\b(?:doña|don|D\.ª|Dña\.|D\.)\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+(?:de|del|la|las|los|y|[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)){1,4}",
            "[PERSONA INTERESADA]",
        ),
        (r"\b\d{7,8}[-\s]?[A-HJ-NP-TV-Z]\b", "[ID-ANONIMIZADO]"),
        (r"\b[XYZ]\d{7}[-\s]?[A-HJ-NP-TV-Z]\b", "[ID-ANONIMIZADO]"),
    ]
    out = text
    for pat, repl in patterns:
        out = re.sub(pat, repl, out)
    return out


def _assert_no_pii(text: str, item_id: str) -> None:
    dni_hits = re.findall(r"\b\d{8}[A-HJ-NP-TV-Z]\b|\b[XYZ]\d{7}[A-HJ-NP-TV-Z]\b", text)
    if dni_hits:
        raise ValueError(f"PII leak detected in {item_id}: {dni_hits}")


def build_letter_test_set() -> list[dict[str, Any]]:
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = RAW_CACHE_DIR / "InformeGeneralCCR2018_Anexos_v1.pdf"
    if not pdf_path.exists():
        print(f"Downloading Andalusian Anexo I PDF -> {pdf_path}")
        _download_file(ANDALUCIA_PDF_URL, pdf_path)

    reader = PdfReader(str(pdf_path))
    items: list[dict[str, Any]] = []

    for spec in HEALTH_LETTER_SPECS:
        raw = reader.pages[spec["page_index"]].extract_text() or ""
        text = _clean_andalucia_page(raw)
        _assert_no_pii(text, spec["id"])
        items.append(
            {
                "id": spec["id"],
                "group": "health",
                "in_report1_17": True,
                "language": "es",
                "is_synthetic": False,
                "title": spec["title"],
                "source_url": ANDALUCIA_PDF_URL,
                "text": text,
                "gold_topic": spec["gold_topic"],
                "gold_has_action": spec["gold_has_action"],
                "gold_action": spec["gold_action"],
                "gold_has_deadline": spec["gold_has_deadline"],
                "gold_deadline_type": spec["gold_deadline_type"],
                "gold_deadline": spec["gold_deadline"],
                "gold_source_sentence": spec["gold_source_sentence"],
                "notes": spec["notes"],
            }
        )

    boe_cache_dir = RAW_CACHE_DIR / "boe"
    boe_cache_dir.mkdir(parents=True, exist_ok=True)

    for spec in BOE_SPECS:
        boe_id = spec["boe_id"]
        xml_path = boe_cache_dir / f"{boe_id}.xml"
        if not xml_path.exists():
            print(f"Downloading {boe_id} XML -> {xml_path}")
            _download_file(f"https://www.boe.es/diario_boe/xml.php?id={boe_id}", xml_path)

        root = ET.fromstring(xml_path.read_bytes())
        texto = root.find(".//texto")
        if texto is None:
            raise RuntimeError(f"Missing <texto> in {boe_id}")

        paras: list[str] = []
        for el in texto:
            if el.tag != "p":
                continue
            p_text = " ".join("".join(el.itertext()).split())
            if not p_text:
                continue
            # Drop appended recipient tables when stored as <p> lines
            if p_text.upper().startswith("EXPEDIENTE TITULAR") or re.match(
                r"^rc\d+/", p_text, flags=re.IGNORECASE
            ):
                break
            paras.append(p_text)
            if len(paras) >= spec["max_paras"]:
                break

        body = _sanitize_pii("\n\n".join(paras))
        _assert_no_pii(body, spec["id"])
        items.append(
            {
                "id": spec["id"],
                "group": "administrative",
                "in_report1_17": spec["in_report1_17"],
                "language": "es",
                "is_synthetic": False,
                "title": spec["title"],
                "source_url": f"https://www.boe.es/buscar/doc.php?id={boe_id}",
                "text": body,
                "gold_topic": spec["gold_topic"],
                "gold_has_action": spec["gold_has_action"],
                "gold_action": spec["gold_action"],
                "gold_has_deadline": spec["gold_has_deadline"],
                "gold_deadline_type": spec["gold_deadline_type"],
                "gold_deadline": spec["gold_deadline"],
                "gold_source_sentence": _sanitize_pii(spec["gold_source_sentence"]),
                "notes": spec["notes"],
            }
        )

    out_path = DATA_DIR / "letter_test_set.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(items)} public letters -> {out_path}")
    return items


def build_stress_test_set() -> list[dict[str, Any]]:
    """Harder-conditions test set (Final Report Sec. 6.2 & Report 1 Sec. 3.1).

    Catalan R4 notices, .eml email threads, noisy OCR scans, and synthetic
    Ley 39/2015 multi-date examples (flagged is_synthetic=True).
    """
    stress_items: list[dict[str, Any]] = [
        {
            "id": "stress_ca_01_cribratge",
            "condition": "catalan_r4",
            "group": "health",
            "language": "ca",
            "is_synthetic": True,
            "title": "Català: Invitació programa detecció precoç càncer de còlon (model R4)",
            "text": (
                "Benvolgut senyor o senyora,\n\n"
                "El Programa de Detecció Precoç de Càncer de Còlon del Departament de Salut s'adreça a persones d'entre 50 i 69 anys.\n"
                "Per participar-hi, recolliu el tub de mostra seguint el fullet i porteu-lo a la farmàcia col·laboradora.\n"
                "Si no el podeu portar el mateix dia, podeu guardar el tub a la nevera com a màxim tres dies."
            ),
            "gold_topic": "Invitació al programa de cribratge de càncer de còlon en català.",
            "gold_has_action": True,
            "gold_action": "Recollir la mostra i portar el tub a la farmàcia col·laboradora.",
            "gold_has_deadline": True,
            "gold_deadline_type": "relative_period",
            "gold_deadline": "com a màxim tres dies a la nevera",
            "gold_source_sentence": "Si no el podeu portar el mateix dia, podeu guardar el tub a la nevera com a màxim tres dies.",
        },
        {
            "id": "stress_ca_02_ajuntament",
            "condition": "catalan_r4",
            "group": "administrative",
            "language": "ca",
            "is_synthetic": True,
            "title": "Català: Requeriment d'esmena d'ajut municipal",
            "text": (
                "Notificació de tràmit d'esmena — Ajuntament.\n\n"
                "En relació amb la vostra sol·licitud d'ajut al lloguer, manca aportar el certificat de convivència vigent.\n"
                "D'acord amb la Llei 39/2015, disposeu d'un termini de deu dies hàbils a comptar des de l'endemà de la recepció d'aquesta notificació per presentar la documentació al registre municipal.\n"
                "Si no la presenteu, es considerarà que desistiu de la petició. Contra la resolució definitiva podreu interposar recurs potestatiu de reposició en el termini d'un mes."
            ),
            "gold_topic": "Falta un document en la sol·licitud d'ajut al lloguer.",
            "gold_has_action": True,
            "gold_action": "Presentar el certificat de convivència al registre municipal.",
            "gold_has_deadline": True,
            "gold_deadline_type": "relative_period",
            "gold_deadline": "deu dies hàbils des de l'endemà de la recepció",
            "gold_source_sentence": "D'acord amb la Llei 39/2015, disposeu d'un termini de deu dies hàbils a comptar des de l'endemà de la recepció d'aquesta notificació per presentar la documentació al registre municipal.",
        },
        {
            "id": "stress_ca_03_informativa",
            "condition": "catalan_r4",
            "group": "health",
            "language": "ca",
            "is_synthetic": True,
            "title": "Català: Resultat negatiu sense cita pendent",
            "text": (
                "Us comuniquem que el resultat de la prova de sang oculta en femta ha estat negatiu (normal).\n"
                "Com que ja heu superat els 69 anys, finalitza el seguiment dins del programa preventiu i no cal repetir la prova.\n"
                "Si noteu molèsties intestinals, consulteu el vostre metge o metgessa de capçalera."
            ),
            "gold_topic": "Resultat normal de la prova i fi del programa per edat.",
            "gold_has_action": False,
            "gold_action": "No heu de fer res ara; consulteu el metge només si teniu molèsties.",
            "gold_has_deadline": False,
            "gold_deadline_type": "none",
            "gold_deadline": "none",
            "gold_source_sentence": "Com que ja heu superat els 69 anys, finalitza el seguiment dins del programa preventiu i no cal repetir la prova.",
        },
        {
            "id": "stress_eml_01_cita",
            "condition": "email_eml",
            "group": "health",
            "language": "es",
            "is_synthetic": True,
            "title": "Email: Recordatorio de cita médica con instrucciones de ayuno",
            "text": (
                "Asunto: Confirmación de cita en Cardiología — Hospital Clínic\n"
                "De: citaciones@salud-ejemplo.es\n\n"
                "Estimado/a paciente:\n"
                "Le recordamos que tiene programada una consulta presencial en el Servicio de Cardiología (Planta 2, Sala 14) el 18 de enero de 2027 a las 10:30 horas.\n"
                "Deberá acudir en ayunas desde 8 horas antes de la prueba y traer su tarjeta sanitaria.\n"
                "Si no puede asistir, avísenos con al menos 48 horas de antelación llamando al 900 000 000.\n"
                "--\nAviso legal: Este correo es confidencial."
            ),
            "gold_topic": "Recordatorio de cita médica en Cardiología.",
            "gold_has_action": True,
            "gold_action": "Acudir a Cardiología en ayunas (8 horas antes) con la tarjeta sanitaria.",
            "gold_has_deadline": True,
            "gold_deadline_type": "hard_date",
            "gold_deadline": "18 de enero de 2027 a las 10:30 horas",
            "gold_source_sentence": "Le recordamos que tiene programada una consulta presencial en el Servicio de Cardiología (Planta 2, Sala 14) el 18 de enero de 2027 a las 10:30 horas.",
        },
        {
            "id": "stress_eml_02_newsletter",
            "condition": "email_eml",
            "group": "health",
            "language": "es",
            "is_synthetic": True,
            "title": "Email: Boletín informativo del centro cívico (sin obligación)",
            "text": (
                "Asunto: Actividades de invierno para personas mayores — Centro Cívico\n"
                "De: informacion@ayuntamiento-ejemplo.es\n\n"
                "Hola,\n"
                "Le informamos del horario habitual de nuestros talleres de memoria y paseo saludable, abiertos los 365 días del año en horario de mañana.\n"
                "No es necesario realizar ningún trámite ni responder a este mensaje si no desea apuntarse.\n"
                "Si prefiere darse de baja de este boletín, pulse el enlace inferior."
            ),
            "gold_topic": "Boletín informativo sobre talleres voluntarios del centro cívico.",
            "gold_has_action": False,
            "gold_action": "No necesita hacer ningún trámite.",
            "gold_has_deadline": False,
            "gold_deadline_type": "none",
            "gold_deadline": "none",
            "gold_source_sentence": "No es necesario realizar ningún trámite ni responder a este mensaje si no desea apuntarse.",
        },
        {
            "id": "stress_eml_03_hacienda",
            "condition": "email_eml",
            "group": "administrative",
            "language": "es",
            "is_synthetic": True,
            "title": "Email: Aviso de pago tributario IBI",
            "text": (
                "Asunto: Notificación de liquidación del Impuesto sobre Bienes Inmuebles\n"
                "De: tributos@ayuntamiento-ejemplo.es\n\n"
                "Estimado/a contribuyente:\n"
                "Se ha emitido la liquidación anual del Impuesto sobre Bienes Inmuebles correspondiente a su vivienda.\n"
                "Deberá efectuar el ingreso del importe de 312,40 euros en las entidades bancarias colaboradoras o por sede electrónica.\n"
                "El plazo límite de pago en período voluntario finaliza el 20 de noviembre de 2026."
            ),
            "gold_topic": "Pago del recibo anual del Impuesto sobre Bienes Inmuebles (IBI).",
            "gold_has_action": True,
            "gold_action": "Pagar 312,40 euros en su banco o por internet.",
            "gold_has_deadline": True,
            "gold_deadline_type": "hard_date",
            "gold_deadline": "20 de noviembre de 2026",
            "gold_source_sentence": "El plazo límite de pago en período voluntario finaliza el 20 de noviembre de 2026.",
        },
        {
            "id": "stress_ocr_01_degraded",
            "condition": "noisy_ocr",
            "group": "administrative",
            "language": "es",
            "is_synthetic": True,
            "title": "OCR ruidoso: Subsanación con saltos de línea y guiones",
            "text": (
                "SUBDIRECClON GENERAL DE PRESTAClONES\n"
                "Ref. Expte: 2026/00412-B\n"
                "Por el pre-sente escrito se le requie-re para que, en un pla-zo de 10 dias habi-\n"
                "les desde el dia siguiente a la notificacion, aporte fotocopia del libro de fami-\n"
                "lia y certificado bancario. En caso contrario se archivara su solicitud.\n"
                "Contra esta resolucion podra interponer recurso en el plazo de un mes."
            ),
            "gold_topic": "Requerimiento de documentos para su solicitud de prestación.",
            "gold_has_action": True,
            "gold_action": "Entregar fotocopia del libro de familia y certificado bancario.",
            "gold_has_deadline": True,
            "gold_deadline_type": "relative_period",
            "gold_deadline": "plazo de 10 días hábiles desde el día siguiente a la notificación",
            "gold_source_sentence": "Por el pre-sente escrito se le requie-re para que, en un pla-zo de 10 dias habi- les desde el dia siguiente a la notificacion, aporte fotocopia del libro de fami- lia y certificado bancario.",
        },
        {
            "id": "stress_ocr_02_exit",
            "condition": "noisy_ocr",
            "group": "health",
            "language": "es",
            "is_synthetic": True,
            "title": "OCR ruidoso: Carta de salida por edad sin acentos",
            "text": (
                "PROGRAMA DE DETECCION PRECOZ\n"
                "Su prueba de sangre oculta en heces ha sido NEGATIVA (normal).\n"
                "Como el programa cubre hasta los 69 anos y usted supera esa edad cuando\n"
                "tocaria la siguiente prueba dentro de dos anos, ha finalizado su control preventivo.\n"
                "Si nota sintomas acuda a su medico."
            ),
            "gold_topic": "Resultado normal de la prueba y salida del programa por edad.",
            "gold_has_action": False,
            "gold_action": "No debe hacer nada ahora; ir al médico solo si tiene síntomas.",
            "gold_has_deadline": False,
            "gold_deadline_type": "none",
            "gold_deadline": "none",
            "gold_source_sentence": "Como el programa cubre hasta los 69 anos y usted supera esa edad cuando tocaria la siguiente prueba dentro de dos anos, ha finalizado su control preventivo.",
        },
        {
            "id": "stress_synth_01_multidate_ley39",
            "condition": "synthetic_multidate_ley39",
            "group": "administrative",
            "language": "es",
            "is_synthetic": True,
            "title": "Sintética Ley 39/2015: Varios plazos en un párrafo",
            "text": (
                "Resolución de fecha 14 de octubre de 2026 por la que se requiere documentación.\n"
                "En cumplimiento de la Ley 39/2015, se concede un plazo de diez días hábiles contados desde el día siguiente al de la recepción para presentar el justificante de empadronamiento.\n"
                "Transcurrido dicho término sin cumplimentar el trámite, se tendrá por desistido el expediente. Contra la resolución de desistimiento podrá interponerse recurso de alzada en el plazo de un mes o recurso contencioso-administrativo en dos meses."
            ),
            "gold_topic": "Requerimiento para entregar el justificante de empadronamiento.",
            "gold_has_action": True,
            "gold_action": "Entregar el justificante de empadronamiento.",
            "gold_has_deadline": True,
            "gold_deadline_type": "relative_period",
            "gold_deadline": "diez días hábiles desde el día siguiente a la recepción",
            "gold_source_sentence": "En cumplimiento de la Ley 39/2015, se concede un plazo de diez días hábiles contados desde el día siguiente al de la recepción para presentar el justificante de empadronamiento.",
        },
        {
            "id": "stress_synth_02_ley39_alegaciones",
            "condition": "synthetic_multidate_ley39",
            "group": "administrative",
            "language": "es",
            "is_synthetic": True,
            "title": "Sintética Ley 39/2015: Trámite de audiencia con fecha de emisión pasada",
            "text": (
                "Con fecha 3 de septiembre de 2026 se dictó acuerdo de incoación en el expediente de ayuda a la dependencia.\n"
                "De acuerdo con el artículo 82 de la Ley 39/2015, dispone de un plazo máximo de quince días hábiles a contar desde la notificación de esta carta para formular alegaciones y aportar documentos médicos actualizados."
            ),
            "gold_topic": "Trámite de audiencia en expediente de ayuda a la dependencia.",
            "gold_has_action": True,
            "gold_action": "Presentar alegaciones y documentos médicos actualizados si desea responder.",
            "gold_has_deadline": True,
            "gold_deadline_type": "relative_period",
            "gold_deadline": "quince días hábiles desde la notificación",
            "gold_source_sentence": "De acuerdo con el artículo 82 de la Ley 39/2015, dispone de un plazo máximo de quince días hábiles a contar desde la notificación de esta carta para formular alegaciones y aportar documentos médicos actualizados.",
        },
    ]

    out_path = DATA_DIR / "stress_test_set.json"
    out_path.write_text(json.dumps(stress_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(stress_items)} stress-test items -> {out_path}")
    return stress_items


def _write_minimal_pdf(path: Path, lines: list[str]) -> None:
    """Create a minimal valid single-page PDF 1.4 containing Latin-1 text."""
    encoded_lines = []
    y = 760
    for line in lines:
        safe = (
            line.encode("latin-1", errors="replace")
            .decode("latin-1")
            .replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )
        encoded_lines.append(f"BT /F1 11 Tf 50 {y} Td ({safe}) Tj ET")
        y -= 16
        if y < 60:
            break
    stream_bytes = ("\n".join(encoded_lines) + "\n").encode("latin-1")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >> endobj\n",
        f"5 0 obj << /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
        + stream_bytes
        + b"endstream\nendobj\n",
    ]

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    path.write_bytes(bytes(body) + b"".join(xref) + trailer)


def build_sample_inputs(
    letter_items: list[dict[str, Any]], stress_items: list[dict[str, Any]]
) -> None:
    """Create sample .txt, .eml, and .pdf files so teammates can test every input mode."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    by_id = {item["id"]: item for item in letter_items}
    stress_by_id = {item["id"]: item for item in stress_items}

    (SAMPLE_DIR / "sample_health_kit_es.txt").write_text(
        by_id["health_02"]["text"], encoding="utf-8"
    )
    (SAMPLE_DIR / "sample_exit_trap_es.txt").write_text(
        by_id["health_13"]["text"], encoding="utf-8"
    )
    (SAMPLE_DIR / "sample_boe_subsanacion_es.txt").write_text(
        by_id["admin_01_boe_2012_11817"]["text"], encoding="utf-8"
    )
    (SAMPLE_DIR / "sample_catalan_notice_ca.txt").write_text(
        stress_by_id["stress_ca_02_ajuntament"]["text"], encoding="utf-8"
    )

    # Real RFC 5322 .eml file (plain + HTML multipart)
    msg = EmailMessage()
    msg["Subject"] = "Notificación de liquidación del Impuesto sobre Bienes Inmuebles"
    msg["From"] = "Oficina Tributaria Municipal <tributos@ayuntamiento-ejemplo.es>"
    msg["To"] = "usuario@ejemplo.es"
    msg["Date"] = "Tue, 10 Nov 2026 09:30:00 +0100"
    plain_body = (
        "Estimado/a contribuyente:\n\n"
        "Se ha emitido la liquidación anual del Impuesto sobre Bienes Inmuebles (IBI).\n"
        "Deberá efectuar el ingreso del importe de 312,40 euros en las entidades bancarias "
        "colaboradoras o mediante sede electrónica.\n"
        "El plazo límite de pago en período voluntario finaliza el 20 de noviembre de 2026.\n\n"
        "Atentamente,\nServicio de Gestión Tributaria"
    )
    msg.set_content(plain_body)
    msg.add_alternative(
        f"<html><body><p>{plain_body.replace(chr(10), '<br>')}</p></body></html>",
        subtype="html",
    )
    (SAMPLE_DIR / "sample_ibi_email.eml").write_bytes(msg.as_bytes())

    # Valid sample .pdf containing BOE-B-2012-11817 body text
    pdf_lines = [
        "Resolución de notificación de trámite de subsanación (BOE-B-2012-11817)",
        "",
        "Por el presente anuncio, en cumplimiento de lo dispuesto en el artículo 59.5",
        "de la Ley 30/1992, se notifica a los reclamantes para que, en un plazo de",
        "diez días subsanen la falta o acompañen los documentos preceptivos en relación",
        "con los expedientes iniciados ante este órgano, con indicación de que, si así",
        "no lo hicieran, se les tendrá por desistidos de su petición.",
        "",
        "Contra las respectivas resoluciones puede interponerse recurso de reposición",
        "en el plazo de un mes o recurso contencioso-administrativo en dos meses.",
    ]
    _write_minimal_pdf(SAMPLE_DIR / "sample_boe_notice.pdf", pdf_lines)
    print(f"Created sample .txt, .eml, and .pdf files -> {SAMPLE_DIR}")


def _strip_html(raw_html: str) -> str:
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", raw_html, flags=re.S | re.I)
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    return " ".join(txt.split())


def download_external_datasets() -> None:
    """Download public simplification corpora into git-ignored data/external/ and
    prepare data/simplification_benchmark.json using source-document grouped splits.
    """
    import pandas as pd

    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    benchmark: list[dict[str, Any]] = []

    # 1. ClaraMed (CLARA-MeD/claramed5000, CC BY-NC 4.0)
    claramed_parquet = EXTERNAL_DIR / "claramed5000.parquet"
    if not claramed_parquet.exists():
        print("Downloading CLARA-MeD/claramed5000...")
        _download_file(
            "https://huggingface.co/datasets/CLARA-MeD/claramed5000/resolve/main/data/train-00000-of-00001-b6d519411c191aa1.parquet",
            claramed_parquet,
        )
    df_clara = pd.read_parquet(claramed_parquet)
    # Deterministic 5-fold group split by first 24 chars of SOURCE (source-cluster proxy)
    # so near-identical / contiguous source excerpts never leak across folds.
    df_clara["fold"] = df_clara["SOURCE"].astype(str).apply(
        lambda s: sum(ord(c) for c in s[:24]) % 5
    )
    clara_test = df_clara[df_clara["fold"] == 0].head(40)
    for idx, row in clara_test.iterrows():
        benchmark.append(
            {
                "id": f"claramed_{idx}",
                "dataset": "ClaraMed",
                "domain": "medical",
                "source": str(row["SOURCE"]),
                "reference": str(row["TARGET"]),
            }
        )
    print(f"Loaded ClaraMed ({len(df_clara)} rows; 40 test-fold rows added to benchmark)")

    # 2. SomosNLP lenguaje-claro-dataset (administrative plain language)
    somos_parquet = EXTERNAL_DIR / "lenguaje_claro.parquet"
    if not somos_parquet.exists():
        print("Downloading somosnlp/lenguaje-claro-dataset...")
        _download_file(
            "https://huggingface.co/datasets/somosnlp/lenguaje-claro-dataset/resolve/main/data/train-00000-of-00001.parquet",
            somos_parquet,
        )
    df_somos = pd.read_parquet(somos_parquet)
    for idx, row in df_somos.tail(15).iterrows():
        src = re.sub(r"^Escribe el siguiente texto en lenguaje claro:\s*", "", str(row["question"]))
        benchmark.append(
            {
                "id": f"somosnlp_{idx}",
                "dataset": "SomosNLP-LenguajeClaro",
                "domain": "administrative",
                "source": src.strip(),
                "reference": str(row["answer"]).strip(),
            }
        )
    print(f"Loaded SomosNLP lenguaje-claro ({len(df_somos)} rows; 15 added to benchmark)")

    # 3. LengClaro2023 (baguera001/LengClaro2023 — 7 Spanish Social Security procedures)
    lc_dir = EXTERNAL_DIR / "lengclaro2023"
    lc_dir.mkdir(parents=True, exist_ok=True)
    for doc_idx in range(1, 8):
        orig_path = lc_dir / f"{doc_idx}_original.html"
        clear_path = lc_dir / f"{doc_idx}_LengClaro.html"
        base = "https://raw.githubusercontent.com/baguera001/LengClaro2023/main"
        if not orig_path.exists():
            _download_file(f"{base}/{doc_idx}_original.html", orig_path)
        if not clear_path.exists():
            _download_file(f"{base}/{doc_idx}_LengClaro.html", clear_path)
        src_txt = _strip_html(orig_path.read_text(encoding="utf-8", errors="replace"))
        ref_txt = _strip_html(clear_path.read_text(encoding="utf-8", errors="replace"))
        benchmark.append(
            {
                "id": f"lengclaro2023_{doc_idx}",
                "dataset": "LengClaro2023",
                "domain": "administrative",
                "source": src_txt[:1800],
                "reference": ref_txt[:1200],
            }
        )
    print("Loaded LengClaro2023 (7 Social Security procedures added to benchmark)")

    # 4. ClearSim (gplsi/discriminative_clearsim_es — gated Apache 2.0 on HF)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    clearsim_train = EXTERNAL_DIR / "clearsim_train.csv"
    if hf_token and not clearsim_train.exists():
        try:
            resp = requests.get(
                "https://huggingface.co/datasets/gplsi/discriminative_clearsim_es/resolve/main/train.csv",
                headers={"Authorization": f"Bearer {hf_token}"},
                timeout=30,
            )
            resp.raise_for_status()
            clearsim_train.write_bytes(resp.content)
            print("Downloaded ClearSim train.csv (test split intentionally excluded).")
        except Exception as exc:
            print(f"Note: ClearSim download skipped ({exc}).")
    elif not clearsim_train.exists():
        print(
            "Note: gplsi/discriminative_clearsim_es requires accepting dataset terms on "
            "Hugging Face and setting HF_TOKEN env var. Skipping ClearSim download cleanly."
        )

    bench_path = DATA_DIR / "simplification_benchmark.json"
    bench_path.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(benchmark)} simplification benchmark items -> {bench_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build public AHCT letter & simplification datasets.")
    parser.add_argument(
        "--download-external",
        action="store_true",
        help="Also download ClaraMed, SomosNLP Lenguaje Claro, LengClaro2023, and ClearSim (if HF_TOKEN set).",
    )
    args = parser.parse_args()

    letters = build_letter_test_set()
    stress = build_stress_test_set()
    build_sample_inputs(letters, stress)
    if args.download_external:
        download_external_datasets()
    return 0


if __name__ == "__main__":
    sys.exit(main())
