from configuracion import *
from datos import cargar_datos, limpiar_textos
from atipicos import detectar_atipicos
from sentimiento import clasificar_sentimiento, validar_sentimiento
from topicos import topicos_por_sentimiento, comparar_fuentes
from precio import analizar_precio
from interactivas import graficas_interactivas
from reporte import imprimir_resumen, crear_reporte
parametros = leer_parametros()
registros, dmo = cargar_datos(parametros)
registros, resumen_datos = limpiar_textos(parametros, registros)
modelo_embeddings, vectores, vectores_n, atipicos, ngramas, atipicos_por_fuente, normales = detectar_atipicos(registros, parametros)
sent, por_rol, positivos, negativos = clasificar_sentimiento(parametros, normales)
validacion, real, mascara = validar_sentimiento(parametros, normales)
tit, pal = parametros.titulo, parametros.paleta
colores = plt.get_cmap(pal)
fuentes = [dmo] + sorted(set(registros["fuente"]) - {dmo})
puntos = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=parametros.semilla).fit_transform(vectores)
topicos, reporte_topicos = topicos_por_sentimiento(normales, parametros, vectores_n)
tabla_fuente, comparacion_fuente, comparacion_sent, similitud, indice_alineacion, linea_base, distancia_js, p_sentimiento, tabla_por_fuente = comparar_fuentes(
    normales, parametros, dmo, sent, vectores_n, fuentes, topicos)
precio_por_fuente, contexto_precio, top_precio, umbral_precio, p_precio = analizar_precio(normales, modelo_embeddings, vectores_n, fuentes)
relacionados = normales[normales["sobre_precio"]]
parametros.umbral_precio = umbral_precio
carpeta_html, tres, g, frases_html, contexto_html = graficas_interactivas(puntos, registros, normales, topicos, parametros, fuentes, resumen_datos, ngramas, sent, similitud, comparacion_sent, dmo, validacion, real, mascara, pal, tabla_fuente, precio_por_fuente, comparacion_fuente, contexto_precio, colores)
imprimir_resumen(parametros, registros, normales, atipicos_por_fuente, ngramas, atipicos, sent, por_rol, positivos, negativos, validacion, reporte_topicos, tabla_fuente, dmo, indice_alineacion, linea_base, distancia_js, p_sentimiento, precio_por_fuente, contexto_precio, top_precio, p_precio)
crear_reporte(fuentes, colores, tres, reporte_topicos, topicos, tabla_fuente, top_precio, normales, dmo, relacionados, resumen_datos, tit, registros, parametros, g, sent, por_rol, atipicos_por_fuente, indice_alineacion, linea_base, distancia_js, p_sentimiento, p_precio, similitud, validacion, tabla_por_fuente, frases_html, precio_por_fuente, contexto_html, pal, carpeta_html)
datos_limpios = registros
outliers = atipicos[["fuente", "puntaje_outlier", "texto_original"]]
outliers_por_fuente = atipicos_por_fuente
unigramas, bigramas, trigramas = ngramas.values()
sentimiento_por_fuente = sent
topico_sentimiento = topicos
topico_fuente = tabla_fuente
similitud_fuente = similitud
comparacion_sentimiento = comparacion_sent