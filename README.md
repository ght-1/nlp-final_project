# What the Senate Discussed During the Semester

**Topic modelling of the Mexican Senate's plenary debates with BERTopic**

Gustavo Hernández Torres · Natural Language Processing · Hertie School · Fall 2026

---

## Overview

This project explores the topics discussed by the Mexican Senate during the
**First Regular Session of the Third Year of the 66th Legislature**
(September–December 2026). The corpus consists of the official stenographic
transcripts of the Senate's **32 plenary sittings** (sessions 2637–2668).

Using BERTopic with custom embeddings and a custom stop-word list, the model
identifies **79 topics**. Most of them relate to procedural duties the Senate must
fulfil by law (floor management, reception of documents, leaves of absence,
waivers, etc.), while 27 topics capture substantive policy and partisan debate.
This suggests that the chamber spends much of its floor time on its own
bureaucratic processes, and that parliamentary corpora need specialised
pre-processing (domain stop-words, possibly specialised embeddings) to surface
substantive content.

The full write-up is in [GHT_research_note.pdf](GHT_research_note.pdf)
(editable version: [GHT_research_note.docx](GHT_research_note.docx)).

To gain **full access to the data,** send your request via email: gus7ht@gmail.com.

## Pipeline

1. **Data collection** — The list of sittings, dates and URLs was taken from the
   Senate's calendar page (`Data/calendar.html` → `Data/dates_url.csv`). The first
   15 transcripts were web-scraped with `requests` (with random delays between
   requests); the remaining ones were saved manually after the site's anti-bot
   policy blocked further requests.
2. **Extraction** — `extract_transcript()` in [main.py](main.py) parses each HTML
   transcript into a data frame with one row per speaker turn
   (`n_spo`, `n_speaker`, `speaker`, `speech`). Speakers are detected from
   `<strong>` labels starting with "El"/"La" and ending in ":"; text in
   parentheses (stage directions) is removed, and centre-aligned paragraphs are
   checked for hidden speaker turns. The 32 transcripts yield **4,821
   interventions**.
3. **Pre-processing**
   - Interventions shorter than 40 words are dropped (courtesies, motions,
     brief procedural remarks), leaving **2,850 documents**.
   - Stop-words = NLTK Spanish stop-words + 53 parliamentary-jargon terms that
     appear in more than 15% of documents (see `Data/words.csv`).
   - Embeddings are computed with `sentence-transformers` using
     **BAAI/bge-m3** (max sequence length 1,024 tokens, fp16 on GPU) and cached
     in `Data/embeddings_bge_m3_1024.npy`.
4. **Model** — BERTopic (v0.17.4) with the precomputed embeddings, a
   `CountVectorizer` (custom stop-words, n-grams 1–2, `min_df=1`), UMAP
   (15 neighbours, 5 components, cosine metric) and HDBSCAN.
5. **Results & evaluation** — Topic table, per-topic c-TF-IDF bar charts and a
   random sample of five documents per topic are exported to `Results/`.
   Topic diversity and NPMI coherence are computed with Gensim.

## Main results

| Category                               | Topics | Interventions | % of corpus |
|----------------------------------------|-------:|--------------:|------------:|
| Procedural / floor management          |     44 |         1,205 |        42.3 |
| Substantive policy and partisan debate |     27 |           874 |        30.7 |
| Ceremonial and commemorative           |      7 |           184 |         6.5 |
| Interpersonal floor exchanges          |      1 |            11 |         0.4 |
| Outliers (topic −1)                    |     -- |           576 |        20.2 |
| **Total**                              | **79** |     **2,850** |   **100.0** |

- **Topic diversity:** 0.80 (80% of the 790 top words are unique).
- **Coherence (NPMI):** 0.1094 — topics are well separated by vocabulary but not
  always thematically coherent, largely because the same procedural tasks are
  phrased in different ways.

## Repository structure

```
final_project/
├── README.md                    # This file
├── GHT_research_note.pdf        # Research note (final write-up)
├── GHT_research_note.docx       # Research note (editable source)
├── main.py                      # extract_transcript(): HTML transcript → speaker-turn DataFrame
├── pyproject.toml               # Project metadata and dependencies (uv)
├── uv.lock                      # Locked dependency versions
├── .python-version              # Python 3.13
├── .gitignore
│
├── Data/
│   ├── calendar.html            # Saved copy of the Senate's sittings calendar
│   ├── dates_url.csv            # Session number, date and URL of each sitting
│   ├── spo_2637.html … spo_2668.html   # Raw transcripts, one per sitting (not tracked by git)
│   ├── words.csv                # Corpus word frequencies (total, document freq., % of docs)
│   ├── spo2637_stopwords.csv    # Word frequencies from the single-sitting test run (not tracked)
│   └── embeddings_bge_m3_1024.npy      # Cached BGE-M3 document embeddings
│
├── Notebooks/
│   ├── extraction.ipynb         # Scraping: calendar → URL list → transcript download
│   ├── clean_explore.ipynb      # Prototype on one sitting: extraction, filtering, stop-words, first BERTopic run
│   ├── analysis.ipynb           # Full pipeline on the 32 sittings: corpus, stop-words, embeddings, model, outputs, evaluation
│   └── Gemini.md                # Notes from an AI-assisted discussion on parliamentary stop-words
│
└── Results/
    ├── topics.csv               # Topic id, size and name for every topic
    ├── Score_Topic_00.png … Score_Topic_78.png   # Top-10 c-TF-IDF terms per topic (not tracked)
    └── sample_topic_00.csv … sample_topic_78.csv # 5 random documents per topic (not tracked)
```

Files marked *not tracked* are excluded by `.gitignore`; they are regenerated by
the notebooks (transcripts by `extraction.ipynb` or manual download, results by
`analysis.ipynb`).

## Reproducing the analysis

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/). PyTorch is
pulled from the CUDA 13.2 wheel index (see `pyproject.toml`); `analysis.ipynb`
expects an NVIDIA GPU for the embedding step, though cached embeddings in
`Data/embeddings_bge_m3_1024.npy` are reused if present.

```bash
uv sync                                   # create the .venv environment
```

Open the notebooks in VS Code (or any Jupyter front-end) using the `.venv`
kernel. Jupyter itself is not a project dependency; install it with
`uv add --dev jupyter` if needed.

Then run, in order:

1. `Notebooks/extraction.ipynb` — builds `Data/dates_url.csv` and downloads the
   transcripts into `Data/` (`spo_<session>.html`). The Senate's website may
   block automated requests; missing files can be saved manually from
   <https://www.senado.gob.mx/66/version_estenografica>.
2. `Notebooks/analysis.ipynb` — runs the full pipeline and writes the outputs
   to `Results/`.

`Notebooks/clean_explore.ipynb` is an exploratory prototype and is not required
to reproduce the results.

## Use of AI

GitHub Copilot drafted the first versions of the extraction function and the
BERTopic implementation; Gemini helped identify parliamentary stop-words and
drafted the word-frequency function; Microsoft Copilot proofread the research
note. The author designed every step, checked the code, and wrote the analysis
and interpretation. See the research note for details.

## Data source

Senado de la República, *Versiones Estenográficas de las Sesiones Plenarias*,
<https://www.senado.gob.mx/66/version_estenografica> (accessed 19.12.2026).
