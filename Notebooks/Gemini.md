# Modelado de tópicos en el Senado de México con BERTopic: stop words y preprocesamiento

## 1. Disponibilidad de listas de *stop words* parlamentarias
- No existe una lista oficial o estandarizada de *stop words* parlamentarias publicada por el Congreso de la Unión de México.
- En proyectos de NLP sobre el Diario de los Debates o la Gaceta Parlamentaria, se suele combinar vocabulario general en español con términos procedimentales recurrentes.
- Recurso de apoyo para extracción de corpus: repositorio `legismex` en GitHub (`https://github.com`).

## 2. Estrategia recomendada en BERTopic
- Conviene pasar las *stop words* de dominio **únicamente en `CountVectorizer`** (etapa de representación c-TF-IDF) y no eliminarlas antes de calcular los *embeddings*, para preservar el contexto sintáctico al agrupar intervenciones.
- La lista `senado_stopwords` usada como ejemplo es una **plantilla inicial (*seed list*) redactada ad hoc** para esta conversación (sin fuente oficial ni publicación externa). Para citarla metodológicamente, se recomienda derivarla empíricamente de tu corpus (DF/`max_df` e inspección manual).

### Configuración de BERTopic con `CountVectorizer`
```python
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
spanish_stopwords = stopwords.words('spanish')

# Plantilla inicial (seed list) para sesiones ordinarias del Senado de la República
senado_stopwords = [
    # 1. Cargos, protocolo y cortesía en tribuna
    "senador", "senadora", "senadores", "senadoras", "senado",
    "presidente", "presidenta", "presidencia", "vicepresidente", "vicepresidenta",
    "secretario", "secretaria", "secretaría", "mesa", "directiva",
    "compañero", "compañera", "compañeros", "compañeras",
    "colega", "colegas", "asamblea", "pleno", "tribuna", "escaño",
    "venia", "permiso", "palabra", "uso", "voz", "atención",
    "gracias", "muchas", "cuanto", "saludo", "bienvenida", "bienvenido",

    # 2. Proceso legislativo y técnica jurídica
    "iniciativa", "dictamen", "dictámenes", "proyecto", "decreto",
    "ley", "leyes", "reforma", "reforman", "adiciona", "adicionan",
    "deroga", "derogan", "abroga", "modifica", "modifican", "expide",
    "artículo", "artículos", "fracción", "fracciones", "párrafo", "párrafos",
    "inciso", "numeral", "transitorio", "transitorios", "único", "primero", "segundo",
    "comisión", "comisiones", "unidas", "estudios", "legislativos", "puntos", "constitucionales",
    "turno", "túrnese", "gaceta", "parlamentaria", "diario", "debates",
    "orden", "día", "sesión", "ordinaria", "acta", "minuta", "punto", "acuerdo",
    "exhorto", "exhorta", "proposición", "posicionamiento", "reserva", "reservas",

    # 3. Votaciones y dinámica de sala
    "votación", "voto", "votos", "votar", "favor", "contra", "abstención", "abstenciones",
    "aprobado", "aprobada", "aprueba", "desechado", "desechada", "discusión",
    "discutir", "consultar", "consulta", "económica", "nominal", "tablero", "electrónico",
    "quórum", "asistencia", "lista", "sonido", "moción", "rectificación", "hechos", "alusiones",

    # 4. Referencias institucionales y partidistas
    "méxico", "mexicano", "mexicana", "mexicanos", "mexicanas",
    "república", "unión", "congreso", "cámara", "diputados", "federal", "nacional",
    "estado", "estados", "país", "pueblo", "ciudadanía", "ciudadanos", "sociedad",
    "gobierno", "ejecutivo", "poder", "legislativo", "judicial",
    "grupo", "parlamentario", "bancada", "fracción", "partido",
    "morena", "pan", "pri", "pt", "pvem", "verde", "mc", "movimiento", "ciudadano", "prd",

    # 5. Muletillas discursivas de la oratoria parlamentaria
    "hoy", "día", "días", "año", "años", "tiempo", "momento", "parte", "manera",
    "forma", "tema", "temas", "asunto", "asuntos", "problema", "problemas",
    "importante", "importancia", "fundamental", "necesario", "urgente", "grave",
    "hacer", "hace", "hacemos", "hecho", "dar", "dado", "dando", "decir", "dicho",
    "ver", "vemos", "ir", "vamos", "va", "van", "poder", "puede", "pueden", "podemos",
    "debe", "deben", "debemos", "quiero", "queremos", "quisiera", "pedir", "pido",
    "solicito", "solicitar", "presento", "presentar", "someto", "consideración",
    "mismo", "misma", "mismos", "mismas", "cada", "todo", "toda", "todos", "todas",
    "bien", "mal", "así", "aquí", "ahí", "allá", "entonces", "además", "embargo",
    "sino", "aunque", "mientras", "respecto", "relación", "través", "marco", "nivel"
]

stop_words_completas = list(set(spanish_stopwords + senado_stopwords))

vectorizer_model = CountVectorizer(
    stop_words=stop_words_completas,
    ngram_range=(1, 2),
    min_df=5
)

topic_model = BERTopic(
    language="multilingual",
    vectorizer_model=vectorizer_model,
    calculate_probabilities=False,
    verbose=True
)
```

## 3. Filtrado de intervenciones cortas (heurística)
- No existe una regla rígida de "30 palabras"; es una heurística práctica en corpus parlamentarios para reducir turnos administrativos de trámite (y evitar clústeres artificiales o ruido en HDBSCAN).
- Referencias metodológicas mencionadas: ParlaMint / CLARIN-ParlaCAP, documentación de BERTopic (*Tips & Tricks*), y literatura de preprocesamiento/selección léxica en ciencia política computacional (Monroe, Colaresi y Quinn; Denny y Spirling).

```python
import pandas as pd

df['num_palabras'] = df['intervencion'].astype(str).str.split().str.len()
df_filtrado = df[df['num_palabras'] >= 50].copy()

# Opcional: excluir presidencia/secretaría si existe columna de orador
# df_filtrado = df_filtrado[~df_filtrado['orador'].str.contains('Presidente|Secretario', case=False, na=False)]

docs = df_filtrado['intervencion'].tolist()
```

## 4. Extracción empírica de candidatas a *stop words* (top 150)
```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
spanish_stopwords = stopwords.words('spanish')

vectorizer = CountVectorizer(
    stop_words=spanish_stopwords,
    token_pattern=r'(?u)\b[a-záéíóúüñ]{3,}\b'
)

X = vectorizer.fit_transform(docs)
vocabulario = vectorizer.get_feature_names_out()

frecuencia_total = np.asarray(X.sum(axis=0)).ravel()
frecuencia_documental = np.asarray((X > 0).sum(axis=0)).ravel()
porcentaje_docs = (frecuencia_documental / len(docs)) * 100

df_top_palabras = pd.DataFrame({
    'palabra': vocabulario,
    'frecuencia_total': frecuencia_total,
    'en_cuantas_intervenciones': frecuencia_documental,
    'porcentaje_intervenciones': porcentaje_docs.round(2)
}).sort_values(by='porcentaje_intervenciones', ascending=False).head(150)

print(df_top_palabras.head(30).to_string(index=False))
df_top_palabras.to_csv('candidatas_stopwords_senado.csv', index=False, encoding='utf-8-sig')
```

## 5. Referencias metodológicas (Estilo Chicago)

Denny, Matthew J., y Arthur Spirling. «Text Preprocessing for Unsupervised Learning: Why It Matters, When It Misleads, and What to Do About It». *Political Analysis* 26, n.º 2 (2018): 168–189. https://doi.org/10.1017/pan.2017.44.

Erjavec, Tomaž, Maciej Ogrodniczuk, Petya Osenova, Nikola Ljubešić, Kiril Simov, Andrej Pančur y Darja Fišer. «The ParlaMint Corpora of Parliamentary Proceedings». *Language Resources and Evaluation* 57, n.º 1 (2023): 415–448. https://doi.org.

Grootendorst, Maarten. «BERTopic: Neural Topic Modeling with a Class-Based TF-IDF Procedure». *arXiv* (2022). https://doi.org/10.48550/arXiv.2203.05794.

Monroe, Burt L., Michael P. Colaresi y Kevin M. Quinn. «Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict». *Political Analysis* 16, n.º 4 (2008): 372–403. https://doi.org/10.1093/pan/mpn018.
