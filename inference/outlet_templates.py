"""Plantilla constante de cada medio: lo que se le quita al cuerpo antes de clasificar.

Copia literal de la parte de `src/scraper/cleaner.py` del repo IdeoGraphCO
(rama experimentos-colab, commit 4b4bfeb) que aplica `prepare_splits.clean_record`
a todos los textos con los que se entrenan y validan los modelos desde
diciembre de 2026. Un modelo entrenado así espera la misma limpieza al servir;
uno anterior, como `beto-cribado-s42`, no. Cada artefacto dice cuál le toca
(ver `inference/model_input.py`).

Si cambia allá, se vuelve a copiar aquí, sin editar: `tests/test_outlet_templates.py`
compara las dos copias cuando el repo de ML está en la carpeta de al lado. Los
comentarios que nombran otras partes del limpiador se refieren a ese archivo.
"""

from __future__ import annotations

import re

_MESES = (
    "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|"
    "octubre|noviembre|diciembre"
)

# ---------------------------------------------------------------------------
# Plantilla constante por medio (auditoría nov-2026)
# ---------------------------------------------------------------------------
# Frases que un medio repite en casi todas sus notas. No son contenido y sí
# una huella del medio que el clasificador podría usar como atajo: por la
# misma razón src/core/text.py le quita al titular el sufijo del medio. Solo
# líneas COMPLETAS con el texto literal de la plantilla, para no tocar prosa.
# Corren al final de clean_article_text (ver strip_outlet_boilerplate).
# Los conteos son notas de dataset.jsonl (15.160) salvo que se diga otra cosa.
_OUTLET_TEMPLATE_LINES = (
    # elfrente (Ghost): marcadores de los bloques de IA, en 2.271 de sus
    # 2.541 notas del corpus sin filtrar (178 de 197 en el dataset).
    r"Los puntos clave serán generados automáticamente por IA y revisados "
    r"por la redacción de [^\n]{1,60}",
    r"El contexto histórico y los antecedentes serán generados a partir "
    r"del archivo periodístico de [^\n]{1,60}",
    # las2orillas: descargo de sus columnas. El sitio lo publica con la
    # errata "Es es un espacio…" (<h5 class="libre-expresion">): no lo corta
    # este limpiador, así viene en el HTML.
    r"[^\n]{0,30}?\bes un espacio de expresión libre e independiente que "
    r"refleja exclusivamente los puntos de vista de los autores[^\n]*",
    # las2orillas: rótulo gris sobre cada bloque de anuncios ("Anuncios.",
    # "Anuncios.."), en 575 de sus 596 notas sin filtrar.
    r"Anuncios\.{0,3}",
    # Descargos, avisos y lemas fijos.
    r"Este es un espacio de debate que no compromete la opinión de La Silla "
    r"Vacía ni de sus aliados\.?",                                # lasillavacia 36
    r"En PERIÓDICO DEL META estamos comprometidos en generar un periodismo "
    r"de calidad[^\n]*",                                          # periodicodelmeta 16/16
    r"(?:Disclaimer:[ \t]*)?\*?[ \t]*Este artículo fue curado con apoyo de "
    r"inteligencia artificial\.?",                                # pulzo 12
    r"¡Con dignidad Cumplimos!",                                  # dnp 7
    r"Acceso Denegado",                                           # mindeporte 18/18
    r"No tiene permisos para acceder a esta página\.[^\n]*",
    # Comentarios, compartir, suscripción y embebidos.
    r"Lea los comentarios",                                       # cambio 88/94
    r"Lo siento, debes estar conectado para publicar un comentario\.?",  # congresodelospueblos 26
    r"Comments|Fin de los artículos|No hay más artículos para cargar",  # diariooccidente 26/26
    r"Ver mapa del sitio \| Desarrollado por:?[^\n]{0,40}",
    r"- Compartir(?::| en [^\n]{1,25})|- Comentarios",            # minuto30 28/28
    r"Compartir publicación|Suscríbete a nuestras noticias|Blogs y columnistas",
    r"Únete al (?:canal de WhatsApp|voluntariado) de Dignidad & Compromiso",
    r"Sigue a [^\n]{1,40} en sus redes sociales",                 # dignidadycompromiso 175
    r"Si encuentras un error, selecciónalo y presiona Shift \+ Enter[^\n]*",  # elturbion 15
    r"Únase AQUÍ a nuestro WHATSAPP[^\n]*",                       # metropolitano 10
    r"Ver esta publicación en Instagram",                         # 30 en 9 medios
    r"Registra tus datos para recibir actualizaciones de nuestro boletín",
    r"Recibe nuestro boletín en tu correo",
    r"MI SELECCIÓN DE NOTICIAS",                                  # larepublica 44/45
    r"Noticias personalizadas, de acuerdo a sus temas de interés",
    r"Síganos y léanos en Google Discover",
    r"¿Quiere publicar su edicto en línea\?|Contáctenos vía WhatsApp",  # asuntoslegales 29/29
    r"Para consultar contenido premium o profundizar sobre sus temas de "
    r"interés[^\n]*",                                             # elcolombiano 29
    r"Bloque de preguntas y respuestas:",                         # elcolombiano 23
    r"Lee todas las noticias de [^\n]{1,40} hoy aquí\.?",         # pulzo 57
    r"Lea más sobre el tema de la entrada en nuestra Revista:?",  # blogderechoestado 38
    r"Comentario al artículo",
    r"PUBLICACIONES RELACIONADAS:?|- None Found",                 # moe 12/13
    r"Otras publicaciones de [^\n]{1,60} en Proclama del [^\n]{1,20}",  # proclama* 20
    # Metadatos, firmas de redacción y rótulos de sección.
    r"Fecha de publicación(?: real de documento)?:?(?:[ \t]+[^\n]{1,30})?",  # mintrabajo 66/66
    r"AUTOR",                                                     # hoydiariomagdalena 58/58
    r"- Publicado en [A-Z][a-z]{2} \d{1,2}, \d{4}",               # periodicodelmeta, viveelmeta
    r"- Sección [^\n,]{1,30}, Lo Mas Reciente",
    r"- (?:Regionales|Nacionales)|viveelmeta\.com",
    r"- Observatorio Fiscal|- \d+ min de lectura",                # ofiscal y blogs Wix 109
    r"Fuente: Noticiero del llano\.?",                            # noticierodelllano 30
    r"Sala Digital Colmundo",                                     # colmundoradio 8
    r"REDACCIÓN CANAL INSTITUCIONAL",                             # canalinstitucional 26
    r"Fin del comunicado\.?",                                     # concejocartagena 14
    r"Nacional|Nacionales|Destacadas",                            # polodemocratico, elcronista
    # Restos de CTAs con el titular de OTRA nota en la misma línea, que
    # _CTA_BLOCK_PATTERN no veía: "Te puede interesar: …" (canalinstitucional
    # 28 y varios medios más), "También puede leer en Las 2orillas: …", y el
    # "También" que quedaba suelto cuando casaba en mitad de la línea.
    r"Te puede interesar:[^\n]*",
    r"También (?:le )?puede (?:leer|ver|interesar(?:te)?)(?: en [^\n:]{1,30})?:[^\n]*",
    r"Puedes leer:|Te recomendamos:|También",
    # ---- Segunda pasada (23-dic-2026), sobre las 16.157 notas del silver con
    # tope de 2.300 y las 3.722 del gold; los conteos suman las dos.
    # pulzo: resumen de otras dos notas al pie, y el «quiénes somos» del medio
    # del que copia como primer párrafo.
    r"Balance del terremoto, según el presidente",                # pulzo 77
    r"El presidente Abelardo de la Espriella hizo la primera alocución "
    r"presidencial y allí dio actualización oficial[^\n]*",
    r"Polémicas y logros de Petro",                               # pulzo 66
    r"En este análisis hacemos un recorrido por los principales hitos, "
    r"reformas, crisis, escándalos y transformaciones[^\n]*",
    r"El Espectador es el periódico más antiguo del país, fundado el 22 de "
    r"marzo de 1887[^\n]*",                                       # pulzo 40
    r"El Nuevo Día es un medio de comunicación que informa de forma objetiva[^\n]*",
    r"Blu Radio es una cadena de radio colombiana[^\n]*",
    r"Bogotá cuenta con un espacio de información muy completo[^\n]*",
    r"¡?Hola! Somos el noticiero regional más visto en Colombia[^\n]*",
    # elcolombiano: recuadro de tránsito sobre las columnas, y registro.
    r"Pico y Placa Medellín(?:\n[ \t]*(?:lunes|martes|miércoles|jueves|viernes|"
    r"sábado|domingo))?(?:\n[ \t]*\d y \d)?",                    # 38
    r"Para consultar contenido prémium o profundizar sobre sus temas de interés[^\n]*",
    r"Hay más historias por descubrir en EL COLOMBIANO[^\n]*",
    r"Descubre más contenidos de El Colombiano[^\n]*",
    r"Para (?:conocer más|más noticias) sobre [^\n]{3,120}, visite la sección "
    r"[^\n]{3,40} de (?:El Espectador|EL COLOMBIANO)\.?",         # elespectador 26
    # Suscripción, comentarios, redes y muros de registro.
    r"🤖 Nuestra IA te resume el artículo\.?|Puntos clave",       # minuto30 27
    r"Sigue a Minuto30 en Google|Google DiscoverHistorias elegidas para ti[^\n]*",
    r"(?:Periodista)?Únete a nuestro canal en WhatsApp",          # elolfato 28/28
    r"Noticias confiables y al instante, directo en tu celular\.?",
    r"Abrir WhatsApp(?:Leer más de)?",
    r"Más de [Ll]a Silla (?:Vacía|Pódcast):",                     # lasillavacia 17
    r"Contamos cómo funciona la política y el poder en Colombia\.",
    r"Somos un medio digital, independiente y sin muros, fundado en 2009\.",
    r"Un espacio de cuña en Huevos Revueltos[^\n]*|Si tiene interés, escriba a",
    r"Elija ser SúperAmigo\.[^\n]*|En el Detectbot de La Silla Vacía[^\n]*",
    r"Siga el canal de La Silla Vacía[^\n]*|Para más información, ingrese aquí\.",
    r"Todo lo que necesita saber sobre el poder, la deforestación[^\n]*",
    r"Inicia sesión o crea tu cuenta para comentar esta noticia\.|Comparte tu opinión",
    r"Todavía no hay comentarios ?Sé el primero en opinar sobre esta noticia\.",  # elnuevosiglo 21
    r"Ya leíste tus notas gratis\.[^\n]*",                       # diariodelnorte 15
    r"Gracias por valorar La Opinión Digital\.[^\n]*",           # laopinion 16
    r"Siga a Periodismo Público en Google News\.[^\n]*",         # periodismopublico 11/11
    r"RECOMENDAMOS: Únase aquí[^\n]*",                           # metropolitano 16
    r"¿Tiene una denuncia o una historia para contar\?[^\n]*",
    r"Suscríbete a nuestro canal (?:de|en) YouTube[^\n]*",       # cundinamarcaenlinea 17
    r"Para más noticias, síguenos en:",                           # hora13 13/16
    r"Para leer más noticias de Barrancabermeja[^\n]*",          # bvirtualbarranca 14
    r"Escuche (?:aquí la entrevista|la entrevista completa a continuación):",
    r"(?:\]\]>)?[ \t]*Deja una respuesta|\]\]>",                 # congresodelospueblos 55
    r"En reconocimiento al compromiso del equipo de El Turbión[^\n]*",  # elturbion 22
    # Cierres, metadatos y rótulos.
    r"\(?(?:FIN|Fin)\)?\.?",                                      # cabal 33, centrodemocratico 37
    r"Haga clic aquí para (?:ver|acceder a) la noticia completa\.",  # fedesarrollo 33
    r"Para mayor información acceder al documento que se acompaña\.",  # fenalco 15
    r"Leer más(?:Federación Nacional de Biocombustibles|Durante la V Conferencia[^\n]*)?",
    r"Durante la V Conferencia Internacional de Biocombustibles, se presentó el Corolla\.\.\.",
    r"Ver todas las entradas",                                    # indepaz 13
    r"(?:Fuente|Redacci[oó]n): Noticiero del Llano\.?",           # noticierodelllano 20
    r"¡Con dignidad,? cumplimos!",                                # dnp 16
    r"Oficina (?:Asesora )?de Protocolo y Prensa[^\n]{0,45}|Fin del Comunicado",
    r"PromMarketing S\.A\.S\.?",                                  # diariolaguajira 12/15
    r"/ ?(?:la fm|colprensa|el tiempo|LA FM|COLPRENSA|Colprensa|EL TIEMPO)",  # hoydiariomagdalena, diariodelcesar 44
    r"Noticias Santa Marta",                                      # hoydiariomagdalena 23
    r"Poder & Gobierno|Geopolítica Parroquial|Territorio & Poder",  # opinioncaribe 49
    # Una raya sola (viñeta vacía) y la llamada de una nota al pie.
    r"[-–—]|\[\d{1,3}\]",                                         # elespectador 88, revistasur 90
)
_OUTLET_BOILERPLATE_LINES = re.compile(
    r"^[ \t]*(?:" + "|".join(_OUTLET_TEMPLATE_LINES) + r")[ \t]*(?:\n|\Z)",
    re.MULTILINE,
)

# Barras laterales y bloques con titulares de OTRAS notas: se corta desde el
# encabezado hasta el final. Encabezados inequívocos (como en
# _BRAND_CUTOFF_PATTERN), sin la guarda del 50 %: en seguimiento el bloque
# suele ser más largo que la nota. Exigen al menos una línea antes, así que
# nunca vacían un texto; en el corpus el cuerpo que queda mide 643 o más.
_OUTLET_LISTING_CUTOFF = re.compile(
    r"\n[ \t]*(?:"
    # dignidadycompromiso: "Entradas recientes" de WordPress (201 de 430).
    r"(?:Compartir publicación\n[ \t]*)?Buscar artículo\n[ \t]*Entradas recientes"
    # seguimiento: "Más de <sección>" y "Lo Destacado" (29 de 29; en 185 de
    # 185 del corpus, 72.522 de sus 148.407 caracteres en el dataset).
    r"|Tags\n[ \t]*Más de|Lo Destacado"
    # casanarenoticias: lista de sus últimas notas (74 de 74 del corpus).
    r"|Últimos de Casanare Noticias"
    # elolfato: titulares con fecha al pie (13 de 28). metropolitano: 28 titulares.
    r"|Abrir WhatsAppTambién te puede interesar:"
    r"|Aquí otras investigaciones de METROPOLITANO:"
    r")[ \t]*\n[\s\S]*\Z",
)

# Enlace a otra nota con su titular en la misma línea: "Le sugerimos: …",
# "(Leer también: …)". Son unas 900 líneas del dataset y del gold (23-dic-2026),
# y el titular ajeno suele ser político: mete en la nota el encuadre de otra.
# Exige la fórmula al inicio de la línea, dos puntos y a lo sumo 250 caracteres.
# "Además:" y "En contexto:" quedan fuera porque también abren prosa.
_RELATED_HEADLINE_LINE = re.compile(
    r"^[ \t]*[-–•*(👉]{0,3}[ \t]*(?:"
    r"(?:también[ \t]+)?(?:le|te|les)[ \t]+(?:puede|podría)[ \t]+(?:interesar|gustar)"
    r"|puede[ \t]+(?:interesarle|interesarte|conocer)"
    r"|(?:también[ \t]+)?puedes?[ \t]+leer(?:[ \t]+también)?"
    r"|(?:le|te)[ \t]+(?:interesa|sugerimos|recomendamos(?:[ \t]+leer)?|invitamos[ \t]+a[ \t]+leer)"
    r"|quizás?[ \t]+(?:le|te)[ \t]+interese|deberías?[ \t]+leer|sigue[ \t]+leyendo"
    r"|le[ea][ \t]+(?:tambi[eé]n|más|acá|aquí|además)|leer(?:[ \t]+(?:también|más))?"
    r"|no[ \t]+(?:se|te)[ \t]+pierdas?|sugerimos|recomendado|entérese|conozca(?:[ \t]+más)?"
    r"|consulte|vea(?:[ \t]+también)?|ver[ \t]+más(?:[ \t]+tarde)?|más[ \t]+información"
    r"|otras[ \t]+noticias(?:[ \t]+de[ \t]+[^\n:]{3,20})?"
    r")[ \t]*:[^\n]{0,250}(?:\n|\Z)",
    re.MULTILINE | re.IGNORECASE,
)

# colmundoradio abre con titulares de notas vecinas, cada uno con su fecha
# pegada al siguiente: "Titular ajeno\n20 agosto, 2026Cuerpo de la nota" (32 de
# 32). Se corta hasta la última fecha pegada de los primeros 900 caracteres.
_NEIGHBOR_HEADLINES_PREFIX = re.compile(
    r"\A[\s\S]{0,900}\n\d{1,2} (?:" + _MESES + r"), 20\d{2}(?=[^\s,.;)])",
)

# elolfato: el botón del widget queda pegado al primer párrafo.
_GLUED_WIDGET = re.compile(r"^Abrir WhatsApp(?=[A-ZÁÉÍÓÚÑ¿¡“\"«‘])", re.MULTILINE)

# ---------------------------------------------------------------------------
# Limpieza de espacios en blanco excesivos
# ---------------------------------------------------------------------------

_MULTI_NEWLINES = re.compile(r"\n{3,}")
_TRAILING_SPACES = re.compile(r"[ \t]+$", re.MULTILINE)


def _normalize_whitespace(text: str) -> str:
    text = _TRAILING_SPACES.sub("", text)
    text = _MULTI_NEWLINES.sub("\n\n", text)
    return text.strip()


def strip_outlet_boilerplate(text: str) -> str:
    """Quita la plantilla constante por medio y normaliza espacios.

    Borra las líneas de _OUTLET_TEMPLATE_LINES y los enlaces a otras notas, y
    corta los bloques de _OUTLET_LISTING_CUTOFF. Es el último paso de clean_article_text y se
    expone aparte para limpiar textos YA recolectados: volver a pasarles el
    limpiador completo no sirve, porque no es idempotente (ver la nota en
    src/scraper/pipeline.py). Como corre al final, sobre un texto ya limpio
    quita lo mismo que el limpiador actual; lo que no recupera son los
    arreglos de pasos anteriores, que valen solo para lo que se recolecte
    desde ahora. Es idempotente.
    """
    text = _NEIGHBOR_HEADLINES_PREFIX.sub("", text)
    text = _OUTLET_LISTING_CUTOFF.sub("", text, count=1)
    text = _GLUED_WIDGET.sub("", text)
    text = _OUTLET_BOILERPLATE_LINES.sub("", text)
    text = _RELATED_HEADLINE_LINE.sub("", text)
    return _normalize_whitespace(text)
