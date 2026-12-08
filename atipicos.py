from configuracion import *
def detectar_atipicos(registros, parametros):
    modelo_embeddings = SentenceTransformer(MODELO_EMBEDDINGS, device=DISPOSITIVO)
    vectores = modelo_embeddings.encode(registros["texto_light"].tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    registros["outlier"] = False
    registros["puntaje_outlier"] = 0.0
    for indices in registros.groupby("fuente").indices.values():
        if len(indices) < 20:
            continue
        bosque = IsolationForest(contamination= parametros.contaminacion, random_state=parametros.semilla, n_estimators=200)
        registros.loc[indices, "outlier"] = bosque.fit_predict(vectores[indices]) == -1
        registros.loc[indices, "puntaje_outlier"] = -bosque.score_samples(vectores[indices])
    atipicos = registros[registros["outlier"]].sort_values("puntaje_outlier", ascending=False)
    ngramas = {}
    for n, nombre in ((1, "Unigramas"), (2, "Bigramas"), (3, "Trigramas")):
        textos = atipicos["tokens"][atipicos["tokens"].str.split().str.len() >= n]
        if textos.empty:
            ngramas[nombre] = pd.DataFrame(columns=["ngrama", "frecuencia"])
            continue
        vectorizador = CountVectorizer(ngram_range=(n, n))
        frecuencias = np.asarray(vectorizador.fit_transform(textos).sum(axis=0)).ravel()
        orden = np.argsort(-frecuencias)[:15]
        ngramas[nombre] = pd.DataFrame({"ngrama": vectorizador.get_feature_names_out()[orden], "frecuencia": frecuencias[orden]})
    atipicos_por_fuente = registros.groupby("fuente")["outlier"].agg(outliers="sum", proporcion="mean").round(3)
    normales = registros[~registros["outlier"]].reset_index(drop=True)
    vectores_n = vectores[~registros["outlier"].values]
    return modelo_embeddings, vectores, vectores_n, atipicos, ngramas, atipicos_por_fuente, normales
