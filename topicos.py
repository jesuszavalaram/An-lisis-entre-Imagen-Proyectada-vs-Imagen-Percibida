from configuracion import *
from hdbscan import HDBSCAN
def topicos_por_sentimiento(normales, parametros, vectores_n):
    topicos = {}
    normales["topico"] = ""
    filas_reporte = []
    for nombre in ["positivo", "negativo"]:
        mascara_s = (normales["sentimiento"] == nombre).values
        textos = normales.loc[mascara_s, "tokens"].tolist()
        emb = vectores_n[mascara_s]
        letra = nombre[0].upper()
        if len(textos) < parametros.minimo_topicos:
            frecuentes = pd.Series(" ".join(textos).split()).value_counts().head(10)
            topicos[nombre] = pd.DataFrame({"palabras": [", ".join(frecuentes.index)], "porcentaje": [100.0]})
            normales.loc[mascara_s, "topico"] = letra + "-frecuencias"
            print(f"Solo hay {len(textos)} comentarios {nombre}s, se usan las palabras mas frecuentes en lugar de BERTopic")
            continue
        vectorizador = CountVectorizer(ngram_range=(1, 2), min_df=2)
        ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)
        modelo = BERTopic(umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=parametros.semilla),
                  hdbscan_model=HDBSCAN(min_cluster_size=max(10, len(textos) // 100), cluster_selection_method="leaf", prediction_data=True),
                  vectorizer_model=vectorizador, ctfidf_model=ctfidf)
        ids, _ = modelo.fit_transform(textos, embeddings=emb)
        if -1 in ids:
            ids = modelo.reduce_outliers(textos, ids, strategy="embeddings", embeddings=emb)
            modelo.update_topics(textos, topics=ids, vectorizer_model=vectorizador, ctfidf_model=ctfidf)
        ids = np.array(ids)
        grupo = normales[mascara_s].reset_index(drop=True)
        etiquetas = np.empty(len(ids), dtype=object)
        palabras, porcentajes = [], []
        for i, t in enumerate(pd.Series(ids).value_counts().index):
            en_topico = ids == t
            etiquetas[en_topico] = f"{letra}{i + 1}"
            palabras.append(", ".join(w for w, _ in modelo.get_topic(t)[:10]))
            porcentajes.append(round(en_topico.mean() * 100, 1))
            mejor = grupo[en_topico].iloc[np.argmax(emb[en_topico] @ emb[en_topico].mean(axis=0))]
            origen = grupo.loc[en_topico, "fuente"].value_counts(normalize=True).head(3) * 100
            filas_reporte.append({"sentimiento": nombre, "topico": f"{letra}{i + 1}", "palabras": palabras[-1],
                                  "porcentaje": porcentajes[-1], "fuentes": ", ".join(f"{f} {v:.0f}%" for f, v in origen.items()),
                                  "fuente_ejemplo": mejor["fuente"], "comentario_representativo": mejor["texto_light"][:250]})
        topicos[nombre] = pd.DataFrame({"palabras": palabras, "porcentaje": porcentajes})
        normales.loc[mascara_s, "topico"] = etiquetas
    reporte_topicos = pd.DataFrame(filas_reporte)
    for nombre, tabla in topicos.items():
        print(f"\nTópicos en comentarios {nombre}s:")
        print(tabla)
    return topicos, reporte_topicos
def comparar_fuentes(normales, parametros, dmo, sent, vectores_n, fuentes, topicos):
    print("Comparando DMO vs percibido")
    palabras = {f"{n[0].upper()}{i + 1}": p for n, t in topicos.items() for i, p in enumerate(t["palabras"])}
    palabras.update({f"{n[0].upper()}-frecuencias": t["palabras"].iloc[0] for n, t in topicos.items()})
    conteo = pd.crosstab(normales["topico"], normales["fuente"])
    percibida = conteo.drop(columns=dmo).sum(axis=1)
    tabla_fuente = (conteo / conteo.sum() * 100).round(1)
    tabla_fuente.index.name, tabla_fuente.columns.name = "topico", None
    tabla_fuente["percibida"] = (percibida / percibida.sum() * 100).round(1)
    tabla_fuente.insert(0, "palabras", tabla_fuente.index.map(palabras))
    n_dmo = conteo[dmo].sum()
    tabla_fuente["p_ajustado"] = false_discovery_control(
        [fisher_exact([[conteo.loc[k, dmo], n_dmo - conteo.loc[k, dmo]], [percibida[k], percibida.sum() - percibida[k]]])[1]
         for k in conteo.index]).round(4)
    tabla_fuente["brecha"] = tabla_fuente["p_ajustado"] < 0.05
    comparacion_fuente = pd.DataFrame([
        {"topico": k, "fuente": f, "dmo": tabla_fuente.loc[k, dmo], "percibido": tabla_fuente.loc[k, f],
         "diferencia": round(tabla_fuente.loc[k, f] - tabla_fuente.loc[k, dmo], 1),
         "p": fisher_exact([[conteo.loc[k, dmo], n_dmo - conteo.loc[k, dmo]], [conteo.loc[k, f], conteo[f].sum() - conteo.loc[k, f]]])[1]}
        for f in fuentes if f != dmo for k in conteo.index])
    comparacion_fuente["p_ajustado"] = false_discovery_control(comparacion_fuente["p"]).round(4)
    comparacion_fuente["resultado"] = np.where(comparacion_fuente["p_ajustado"] < 0.05, "brecha", "coincidencia")
    comparacion_sent = sent[["pct_positivo"]].copy()
    comparacion_sent["diferencia_vs_dmo"] = (sent["pct_positivo"] - sent.loc[dmo, "pct_positivo"]).round(2)
    p_sentimiento = chi2_contingency(pd.crosstab(normales["rol"], normales["sentimiento"]))[1]
    centros = pd.DataFrame({f: vectores_n[i].mean(axis=0) for f, i in normales.groupby("fuente").indices.items()}).T
    similitud = pd.Series(cosine_similarity(centros.loc[[dmo]], centros.drop(index=dmo))[0], index=centros.drop(index=dmo).index).round(3)
    es_dmo = (normales["fuente"] == dmo).values
    indice_alineacion = round(float(cosine_similarity([vectores_n[es_dmo].mean(axis=0)], [vectores_n[~es_dmo].mean(axis=0)])[0, 0]), 3)
    rng = np.random.default_rng(parametros.semilla)
    mitades = [np.array_split(rng.permutation(np.where(~es_dmo)[0]), 2) for _ in range(30)]
    linea_base = round(float(np.mean([cosine_similarity([vectores_n[a].mean(axis=0)], [vectores_n[b].mean(axis=0)])[0, 0] for a, b in mitades])), 3)
    distancia_js = round(float(jensenshannon(tabla_fuente[dmo] / 100, tabla_fuente["percibida"] / 100, base=2)), 3)
    tabla_por_fuente = pd.DataFrame({
        "topico_dominante": tabla_fuente[fuentes].idxmax().map(lambda k: ", ".join(tabla_fuente.loc[k, "palabras"].split(", ")[:4])),
        "pct_topico": tabla_fuente[fuentes].max(),
        "tono": np.where(sent.loc[fuentes, "pct_positivo"] >= 50, "positivo", "negativo"),
        "pct_positivo": sent.loc[fuentes, "pct_positivo"],
        "similitud_dmo": similitud.reindex(fuentes).fillna(1.0)})
    print("\nTópicos por fuente (% de textos):")
    print(tabla_fuente)
    print("\nCoincidencias y brechas por tópico:")
    print(comparacion_fuente)
    print("\nSentimiento comparado con la DMO:")
    print(comparacion_sent)
    print("p-valor de la diferencia de sentimiento DMO vs percibida:", round(p_sentimiento, 4))
    print("\nSimilitud de cada fuente con la DMO:")
    print(similitud)
    print("\nIndice de alineacion:", indice_alineacion, "| linea base:", linea_base, "| distancia JS de topicos:", distancia_js)
    print("\nCada fuente frente a la DMO:")
    print(tabla_por_fuente)
    return tabla_fuente, comparacion_fuente, comparacion_sent, similitud, indice_alineacion, linea_base, distancia_js, p_sentimiento, tabla_por_fuente
