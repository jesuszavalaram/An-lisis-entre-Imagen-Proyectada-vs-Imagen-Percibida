from configuracion import *
def cargar_datos(parametros):
    print("cargando datos")
    contenido = Path(parametros.csv).read_bytes()
    texto = contenido.decode("utf-8-sig", errors="replace")
    texto = texto if "\ufffd" not in texto else contenido.decode("cp1252", errors="replace")
    registros = pd.read_csv(io.StringIO(texto), sep=None, engine="python")
    columnas = {normalizar(c): c for c in registros.columns}
    textuales = registros[[c for c in registros.columns if not pd.api.types.is_numeric_dtype(registros[c])]]
    parametros.columna_texto = columnas.get(normalizar(parametros.columna_texto)) or textuales.apply(lambda s: s.astype(str).str.len().mean()).idxmax()
    completas = textuales.drop(columns=parametros.columna_texto).loc[:, lambda d: d.notna().mean() > 0.95]
    parametros.columna_fuente = columnas.get(normalizar(parametros.columna_fuente)) or completas.nunique().loc[lambda n: n.between(2, 50)].idxmin()
    registros = registros.dropna(subset=[parametros.columna_texto, parametros.columna_fuente]).reset_index(drop=True)
    registros["fuente"] = registros[parametros.columna_fuente].map(normalizar)
    dmo = normalizar(parametros.etiqueta_dmo)
    dmo = dmo if dmo in set(registros["fuente"]) else next((f for f in registros["fuente"].unique() if dmo in f or f in dmo), None)
    if dmo is None:
        raise SystemExit(f"No se encontro la DMO '{parametros.etiqueta_dmo}'. Fuentes del archivo: {sorted(registros['fuente'].unique())}")
    print(f"Columna de texto: {parametros.columna_texto} | columna de fuente: {parametros.columna_fuente} | DMO: {dmo}")
    registros["rol"] = np.where(registros["fuente"] == dmo, "proyectada (DMO)", "percibida")
    registros["texto_original"] = registros[parametros.columna_texto].astype(str).astype(object)
    return registros, dmo
def limpiar_textos(parametros, registros):
    resumen_datos = pd.DataFrame({"registros": registros.groupby("fuente").size()})
    duplicado = registros.duplicated(subset=["fuente", "texto_original"])
    resumen_datos["duplicados"] = registros[duplicado].groupby("fuente").size()
    registros = registros[~duplicado]
    muestra = registros.sample(frac=1, random_state=parametros.semilla).groupby("fuente").head(2 * MAX_POR_FUENTE)
    resumen_datos["fuera_de_muestra"] = registros.groupby("fuente").size() - muestra.groupby("fuente").size()
    registros = muestra.copy()
    limpio = (registros["texto_original"].str.normalize("NFC")
              .str.replace(MENCION_RE, " ", regex=True)
              .str.replace(r"[^\w\s#.,;:!?¿¡()'\"-]", " ", regex=True))
    registros["texto_light"] = limpio.str.replace(ETIQUETA_RE, r"\1", regex=True).str.replace(ESPACIOS_RE, " ", regex=True).str.strip()
    sin_etiquetas = limpio.str.replace(ETIQUETA_RE, " ", regex=True).str.replace(ESPACIOS_RE, " ", regex=True).str.strip()
    detector = LanguageDetectorBuilder.from_languages(*LENGUAS.values()).build()
    sin_texto = sin_etiquetas.str.split().str.len() < 3
    mejor = sin_etiquetas[~sin_texto].map(lambda t: detector.compute_language_confidence_values(t)[0])
    otro_idioma = mejor.map(lambda c: c.language != LENGUAS[parametros.idioma] and c.value >= 0.9).reindex(registros.index, fill_value=False)
    resumen_datos["excluidos_otro_idioma"] = registros[otro_idioma].groupby("fuente").size()
    resumen_datos["excluidos_vacios"] = registros[sin_texto].groupby("fuente").size()
    registros = registros[~sin_texto & ~otro_idioma].copy()
    registros["texto_light"] = registros["texto_light"].str.split().map(
        lambda palabras: [" ".join(trozo) for trozo in np.array_split(np.array(palabras, dtype=object), -(-len(palabras) // MAX_PALABRAS))])
    registros = registros.explode("texto_light", ignore_index=True)
    resumen_datos["fragmentos"] = registros.groupby("fuente").size()
    registros = registros.sample(frac=1, random_state=parametros.semilla).groupby("fuente").head(MAX_POR_FUENTE)
    resumen_datos["fuera_de_muestra"] += resumen_datos["fragmentos"] - registros.groupby("fuente").size()
    nlp = spacy.load(MODELOS_SPACY[parametros.idioma], disable=["parser", "ner"])
    vacias = {quitar_acentos(w) for w in nlp.Defaults.stop_words}
    registros["tokens"] = [" ".join(quitar_acentos(t.lemma_.lower()) for t in doc
                                    if t.is_alpha and len(t.text) > 2
                                    and quitar_acentos(t.text) not in vacias
                                    and quitar_acentos(t.lemma_.lower()) not in vacias)
                           for doc in nlp.pipe(registros["texto_light"].str.lower(), batch_size=500)]
    vacio = registros["tokens"].str.split().str.len() < 3
    resumen_datos["excluidos_vacios"] = resumen_datos["excluidos_vacios"].add(registros[vacio].groupby("fuente").size(), fill_value=0)
    registros = registros[~vacio].reset_index(drop=True)
    resumen_datos["analizados"] = registros.groupby("fuente").size()
    resumen_datos = resumen_datos.fillna(0).astype(int)
    print(resumen_datos)
    return registros, resumen_datos