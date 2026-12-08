import os
import io
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from pathlib import Path
from html import escape
import argparse
import re
import unicodedata
import webbrowser
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import plotly.express as px
from plotly.offline import get_plotlyjs
from pysentimiento import create_analyzer
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, fisher_exact, false_discovery_control,spearmanr
import torch
import spacy
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from lingua import Language, LanguageDetectorBuilder

CARPETA = Path(__file__).resolve().parent
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
MODELO_EMBEDDINGS = "paraphrase-multilingual-MiniLM-L12-v2"
MODELOS_SPACY = {"es": "es_core_news_sm", "en": "en_core_web_sm"}
LENGUAS = {"es": Language.SPANISH, "en": Language.ENGLISH}
MAX_PALABRAS = 100
MAX_POR_FUENTE = 3000

ENLACE_RE = re.compile(r"https?://\S+|www\.\S+")
MENCION_RE = re.compile(r"@\w+")
ETIQUETA_RE = re.compile(r"#(\w+)")
ESPACIOS_RE = re.compile(r"\s+")

PALETAS = ["viridis", "cividis", "plasma", "inferno", "magma", "turbo"]


def quitar_acentos(texto):
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")

def normalizar(texto):
    return quitar_acentos(str(texto)).strip().lower()


def leer_parametros():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("columna_texto")
    p.add_argument("columna_fuente")
    p.add_argument("etiqueta_dmo")
    p.add_argument("idioma", choices=list(MODELOS_SPACY))
    p.add_argument("titulo")
    p.add_argument("paleta", choices=PALETAS)
    p.add_argument("--contaminacion", default="auto", type=lambda v: v if v == "auto" else float(v))
    p.add_argument("--umbral-polaridad", type=float, default=0)
    p.add_argument("--columna-validacion", default=None)
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--minimo-topicos", type=int, default=50)
    return p.parse_args()