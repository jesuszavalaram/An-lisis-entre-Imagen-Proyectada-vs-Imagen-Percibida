from configuracion import *
def clasificar_sentimiento(parametros, normales):
    print("calculando sentimiento")
    analizador = create_analyzer(task="sentiment", lang=parametros.idioma)
    predicciones = [r.probas for r in analizador.predict(normales["texto_light"].tolist())]
    normales["polaridad"] = [p.get("POS", 0) - p.get("NEG", 0) for p in predicciones]
    normales["sentimiento"] = np.where(normales["polaridad"] >= parametros.umbral_polaridad, "positivo", "negativo")
    sent = normales.groupby("fuente").agg(n=("sentimiento", "size"),
                                          pct_positivo=("sentimiento", lambda s: (s == "positivo").mean() * 100),
                                          polaridad_media=("polaridad", "mean"))
    sent["pct_negativo"] = 100 - sent["pct_positivo"]
    por_rol = normales.groupby("rol")["sentimiento"].apply(lambda s: (s == "positivo").mean() * 100)
    sent = sent.round(2)
    columnas = ["fuente", "rol", "polaridad", "sentimiento", "texto_original"]
    positivos = normales.loc[normales["sentimiento"] == "positivo", columnas]
    negativos = normales.loc[normales["sentimiento"] == "negativo", columnas]
    return sent, por_rol, positivos, negativos
def validar_sentimiento(parametros, normales):
    correlaciones = {c: spearmanr(normales[c], normales["polaridad"], nan_policy="omit") for c in normales.select_dtypes("number")
                 if 2 < normales[c].nunique() <= 11 and (normales[c].dropna() % 1 == 0).all()}
    validas = {c: r[0] for c, r in correlaciones.items() if r[0] > 0 and r[1] < 0.05}
    parametros.columna_validacion = parametros.columna_validacion or max(validas, key=validas.get, default=None)
    if parametros.columna_validacion is None:
        return None, None, None
    calificacion = pd.to_numeric(normales[parametros.columna_validacion], errors="coerce")
    medio = (calificacion.min() + calificacion.max()) / 2
    mascara = calificacion.notna() & (calificacion != medio)
    real = np.where(calificacion[mascara] > medio, "positivo", "negativo")
    validacion = pd.DataFrame(classification_report(real, normales.loc[mascara, "sentimiento"],
                                                    output_dict=True, zero_division=0)).T.round(3)
    print(f"F1 macro contra la calificacion ({parametros.columna_validacion}): {validacion.loc['macro avg', 'f1-score']:.3f}")
    return validacion, real, mascara
