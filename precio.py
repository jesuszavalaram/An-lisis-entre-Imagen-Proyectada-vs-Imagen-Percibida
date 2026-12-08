from configuracion import *
def analizar_precio(normales, modelo_embeddings, vectores_n, fuentes):
    print("Analizando precio, valor y costo")
    concepto = modelo_embeddings.encode("precio, valor, costo", normalize_embeddings=True)
    normales["similitud_precio"] = vectores_n @ concepto
    umbral_precio = round(float(normales["similitud_precio"].mean() + 2 * normales["similitud_precio"].std()), 3)
    normales["sobre_precio"] = normales["similitud_precio"] >= umbral_precio
    relacionados = normales[normales["sobre_precio"]]
    precio_por_fuente = pd.DataFrame({
        "comentarios": normales.groupby("fuente").size(),
        "sobre_precio": relacionados.groupby("fuente").size(),
        "pct_positivo_precio": relacionados.groupby("fuente")["sentimiento"].apply(lambda s: (s == "positivo").mean() * 100),
    }).reindex(fuentes).fillna(0)
    precio_por_fuente["pct_sobre_precio"] = precio_por_fuente["sobre_precio"] / precio_por_fuente["comentarios"] * 100
    precio_por_fuente = precio_por_fuente.round(1)
    p_precio = fisher_exact(pd.crosstab(normales["rol"], normales["sobre_precio"]))[1]
    contexto_precio = {}
    for rol, grupo in relacionados.groupby("rol"):
        conteo = pd.Series(" ".join(grupo["tokens"]).split()).value_counts().head(50)
        cercania = modelo_embeddings.encode(conteo.index.tolist(), normalize_embeddings=True) @ concepto
        contexto_precio[rol] = ", ".join(conteo.index[cercania < umbral_precio][:10])
    top_precio = normales.nlargest(5, "similitud_precio")[["fuente", "similitud_precio", "sentimiento", "texto_light"]]
    print(precio_por_fuente)
    print("Umbral de similitud:", umbral_precio, "| p-valor DMO vs percibida:", round(p_precio, 4))
    for rol, palabras in contexto_precio.items():
        print(f"Contexto en {rol}:", palabras)
    return precio_por_fuente, contexto_precio, top_precio, umbral_precio, p_precio
