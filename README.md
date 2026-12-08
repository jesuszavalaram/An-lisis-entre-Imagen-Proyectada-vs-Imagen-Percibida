# Imagen proyectada vs. imagen percibida de un destino turístico

Proyecto final de [nombre de la materia].

Este programa compara lo que comunica la Organización de Marketing de Destino (DMO) de un lugar con lo que opinan los visitantes en internet. En mi caso lo probé con la Ciudad de México, usando textos de la Secretaría de Turismo como imagen proyectada y reseñas de TripAdvisor, publicaciones de Instagram y comentarios de Reddit como imagen percibida.

El programa recibe un CSV, limpia los textos, detecta comentarios atípicos, clasifica el sentimiento, encuentra los temas de los que se habla y genera un reporte HTML con las gráficas y las diferencias que encontró entre la DMO y los usuarios.

## Autor

[Tu nombre]

## Requisitos

- Python 3.11 o 3.12 (con 3.13 o 3.14 algunas librerías todavía no se instalan bien)
- Conexión a internet solo la primera vez, para descargar los modelos. Después funciona sin internet.

## Instalación

Recomiendo usar un entorno virtual para no mezclar librerías con otros proyectos:

```
python -m venv venv
venv\Scripts\activate          (en Windows)
source venv/bin/activate       (en Linux o Mac)

python -m pip install -r requirements.txt
python -m spacy download es_core_news_sm
```

Si se va a analizar una base en inglés, también hay que descargar `en_core_web_sm`.

Si se tiene tarjeta NVIDIA y se quiere que corra más rápido, hay que instalar primero PyTorch desde https://pytorch.org con la versión de CUDA de la tarjeta. Sin tarjeta gráfica el programa funciona igual, solo tarda más.

Si `hdbscan` no se instala en Windows porque pide Microsoft Visual C++, se puede usar la versión que trae scikit-learn: en `topicos.py` cambiar `from hdbscan import HDBSCAN` por `from sklearn.cluster import HDBSCAN` y quitar `prediction_data=True`.

## Cómo se usa

Se corre desde la terminal con 7 parámetros obligatorios:

```
python analisis_dmo.py <csv> <columna_texto> <columna_fuente> <etiqueta_dmo> <idioma> "<titulo>" <paleta>
```

Ejemplo con mis datos:

```
python analisis_dmo.py cdmx_unificado.csv texto fuente dmo es "CDMX: imagen proyectada vs percibida" cividis
```

| Parámetro | Qué es |
|---|---|
| csv | Archivo con los comentarios de todas las fuentes |
| columna_texto | Nombre de la columna con los comentarios |
| columna_fuente | Nombre de la columna que dice de dónde viene cada comentario |
| etiqueta_dmo | Cómo aparece la DMO en la columna de fuente |
| idioma | `es` o `en` |
| titulo | Título que aparece en el reporte |
| paleta | `viridis`, `cividis`, `plasma`, `inferno`, `magma` o `turbo` (viridis y cividis se ven bien con daltonismo) |

También hay parámetros opcionales para experimentar:

| Parámetro | Por defecto | Para qué sirve |
|---|---|---|
| `--contaminacion` | auto | Proporción de comentarios atípicos por fuente, por ejemplo `0.05` |
| `--umbral-polaridad` | 0 | A partir de qué polaridad un comentario cuenta como positivo |
| `--columna-validacion` | automática | Columna con calificaciones (estrellas) para validar el sentimiento |
| `--minimo-topicos` | 50 | Si un grupo tiene menos comentarios, se usan las palabras más frecuentes en vez de tópicos |
| `--semilla` | 42 | Para que los resultados salgan iguales cada vez |

### Formato del CSV

Cada fila es un comentario. Solo necesita una columna de texto y una de fuente; las demás columnas se ignoran. Puede tener cualquier número de fuentes con cualquier nombre, pero una de ellas tiene que ser la DMO.

Traté de que el programa aguante bases distintas a la mía: detecta solo si el archivo usa coma o punto y coma, si viene en UTF-8 o en la codificación de Windows, y si los nombres de las columnas o de la DMO vienen escritos un poco diferente (mayúsculas, acentos), los encuentra igual.

En el repositorio está `ejemplo.csv`, una muestra pequeña de mi base para probar rápido.

## Qué genera

Al terminar se abre el reporte en el navegador. Todo se guarda en la carpeta `resultados/`:

- `reporte.html`: el reporte completo con pestañas (datos, comentarios analizados, índices, resultados y precio).
- `graficas/`: cada gráfica por separado en HTML.

## Cómo funciona

1. **Limpieza.** Se quitan duplicados, enlaces, menciones y emojis. Con lingua se descartan los textos que no están en el idioma elegido. Los textos largos se parten en pedazos de 100 palabras y se toman máximo 3000 por fuente. Con spaCy se lematizan las palabras y se quitan las stopwords.
2. **Embeddings.** Cada texto se convierte en un vector de 384 números con el modelo `paraphrase-multilingual-MiniLM-L12-v2`. Textos que dicen lo mismo con otras palabras quedan cerca.
3. **Comentarios atípicos.** Isolation Forest sobre los embeddings, entrenando un modelo por fuente. Lo hice así porque con un solo modelo casi todos los textos de la DMO salían como atípicos, ya que escribe muy distinto a los usuarios. De los atípicos se sacan los unigramas, bigramas y trigramas más frecuentes.
4. **Sentimiento.** pysentimiento da la probabilidad de positivo, negativo y neutral. Calculé la polaridad como positivo menos negativo; si es 0 o más, el comentario es positivo. Lo validé contra las estrellas de TripAdvisor.
5. **Tópicos.** BERTopic por separado para comentarios positivos y negativos, con todas las fuentes juntas para que la DMO y los usuarios compartan los mismos tópicos. Usé HDBSCAN en modo `leaf` porque con la configuración normal casi todo caía en un solo tópico.
6. **Comparación.** Para decidir si un tópico es una brecha usé la prueba exacta de Fisher con la corrección de Benjamini-Hochberg. También calculé un índice de alineación (similitud coseno entre la DMO y los usuarios) comparado contra una línea base, y la distancia de Jensen-Shannon entre los tópicos.
7. **Precio, valor y costo.** Se compara cada comentario con el embedding de la frase "precio, valor, costo". Si la similitud es mayor a la media más dos desviaciones estándar, cuento que el comentario habla de precio.

## Resultados con la CDMX

- La DMO y los usuarios tienen casi el mismo tono (82% y 84% de comentarios positivos), sin diferencia significativa.
- Pero hablan de cosas distintas: el índice de alineación fue 0.79 contra una línea base de 0.999, y la distancia entre tópicos fue 0.79.
- La DMO habla sobre todo de templos e historia, ecoturismo y cine. Los usuarios hablan de museos, comida, arquitectura y entretenimiento, y se quejan de filas, precios y limpieza.
- Los usuarios mencionan el precio más de cinco veces que la DMO (4.4% contra 0.8%).
- El modelo de sentimiento obtuvo un F1 macro de 0.73 comparado con las estrellas.

## Limitaciones

- Solo funciona en español o inglés, porque pysentimiento no tiene modelos para otros idiomas.
- Casi todo Reddit quedó fuera porque los comentarios estaban en inglés, y todavía se cuelan algunos comentarios cortos en inglés que el detector no reconoce.
- Los textos de la DMO vienen con errores de OCR y sin acentos desde la base original.
- Con `contamination=auto` salen pocos atípicos en las fuentes de usuarios. Si se quieren más, se puede usar `--contaminacion 0.05`.

## Estructura del proyecto

```
analisis_dmo.py     programa principal, llama a todo en orden
configuracion.py    librerías, constantes y parámetros de la terminal
datos.py            carga del CSV y limpieza de textos
atipicos.py         embeddings, Isolation Forest y n-gramas
sentimiento.py      clasificación y validación del sentimiento
topicos.py          BERTopic y comparación entre DMO y usuarios
precio.py           análisis de precio, valor y costo
interactivas.py     gráficas con Plotly
reporte.py          resumen en consola y reporte HTML
requirements.txt    librerías necesarias
ejemplo.csv         muestra de datos para probar
```

## Referencias

- Benjamini, Y. y Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B, 57*(1), 289-300.
- Fisher, R. A. (1935). *The Design of Experiments*. Oliver & Boyd.
- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv:2203.05794*.
- Liu, F. T., Ting, K. M. y Zhou, Z.-H. (2008). Isolation Forest. *2008 Eighth IEEE International Conference on Data Mining*, 413-422.
- McInnes, L., Healy, J. y Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. *arXiv:1802.03426*.
- Pérez, J. M., Giudici, J. C. y Luque, F. (2021). pysentimiento: A Python toolkit for sentiment analysis and social NLP tasks. *arXiv:2106.09462*.
- Reimers, N. y Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP 2019*.
