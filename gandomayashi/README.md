# Airline Review Text & Sentiment Analysis

A fully offline, script-driven Python pipeline that analyzes passenger review
files for 14 airlines: text analysis, sentiment (positive/negative/neutral),
aspect-level opinion mining, service-rating analysis, traveller-type
breakdowns, time trends, word clouds and 14-airline comparison charts.

**This project has no dashboard, web app or GUI of any kind.** Every result
is a file: Excel workbooks, CSV/Parquet tables and PNG charts, all written
under `outputs/`. You run Python scripts from a terminal; nothing needs a
browser or a running server.

## What it does

For each of the 14 airlines and for the whole market it produces:

- Data quality diagnostics (missing values, duplicates, rating ranges, schema differences)
- Cleaned, standardized review data (`outputs/processed_data/`)
- General text statistics: word counts, top words/bigrams/trigrams, TF-IDF terms
- Sentence-level sentiment (VADER, with optional Transformer/hybrid modes)
- Aspect-level opinion mining for 12 aspects (7 of them tied to the 7 rating
  columns), with negation/intensifier/contrast-aware scoring
- Rating statistics for the 7 service metrics, an overall service-average
  score and airline ranking
- Comparison between numeric ratings and text-derived sentiment
- Traveller-type (Solo/Couple/Family Leisure, Business) breakdowns
- Monthly/quarterly/yearly trend analysis with rolling averages
- Overall/positive/negative word clouds per airline (plus the same three for the whole market)
- 18 standard charts per airline + a full set of 14-airline comparison charts
- One consolidated Excel workbook plus several standalone workbooks

## Project structure

```
gandomayashi/
├── data/                      # optional local copies of raw/interim/processed data
├── config/
│   ├── settings.yaml          # all paths, thresholds and toggles
│   ├── airline_aspects.yaml   # editable aspect keyword/phrase lexicon
│   └── custom_stopwords.txt   # editable extra stopwords
├── src/                       # all pipeline modules (see below)
├── outputs/                   # every generated result (Excel, CSV, PNG, Parquet)
├── tests/                     # pytest unit tests
├── logs/                      # airline_text_analysis.log
├── inspect_dataset.py         # standalone pre-cleaning data inspection
├── main.py                    # CLI entry point (--step ...)
└── requirements.txt
```

Module responsibilities under `src/`:

| Module | Responsibility |
|---|---|
| `config.py` | Loads settings.yaml/airline_aspects.yaml/custom_stopwords.txt, exposes shared constants |
| `data_loader.py` | Discovers and reads every CSV/XLSX/XLS file, merges them, tags rows |
| `data_validator.py` | Column name standardization/aliasing, schema/inspection helpers |
| `data_cleaner.py` | Missing-value handling, deduplication, rating/date coercion, QC flags |
| `text_preprocessor.py` | HTML/URL/email cleanup, sentence/word tokenization, lemmatization |
| `sentiment_analysis.py` | VADER/transformer/hybrid sentiment, negation/contrast handling |
| `aspect_matcher.py` | Keyword/phrase matching against `airline_aspects.yaml` |
| `aspect_sentiment.py` | Clause-level aspect sentiment, long-format aspect table |
| `rating_analysis.py` | 7-metric statistics, service average, ranking, rating-vs-text comparison |
| `traveller_analysis.py` | Traveller-type breakdowns and comparisons |
| `keyword_analysis.py` | Top words/n-grams/TF-IDF, sentiment-specific term tables |
| `time_analysis.py` | Monthly/quarterly/yearly trends, rolling averages |
| `wordcloud_generator.py` | Word cloud image generation |
| `visualization.py` | All matplotlib charts (per-airline and market comparison) |
| `excel_exporter.py` | Writes every Excel/CSV/Parquet output |
| `utils.py` | Logging, filesystem helpers, safe-call wrapper |

## Requirements

- Python 3.10+ (tested with 3.11)
- Windows, macOS or Linux (developed with Windows + PyCharm in mind)

## Setup (Windows + PyCharm)

1. **Install Python 3.11** from python.org, making sure "Add python.exe to PATH" is checked.
2. **Open the project folder in PyCharm** (`File > Open...` and select the `gandomayashi` folder).
3. **Create a virtual environment** (PyCharm: `File > Settings > Project > Python Interpreter > Add Interpreter > Add Local Interpreter > Virtualenv`), or from a terminal inside the project folder:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```
5. **Download the NLTK data used for tokenization/lemmatization** (one-time, needs internet access):
   ```
   python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','wordnet','omw-1.4','stopwords','averaged_perceptron_tagger','averaged_perceptron_tagger_eng']]"
   ```
   Sentiment scoring itself uses VADER (`vaderSentiment`), which ships its
   own lexicon and needs no separate download.
6. **Point the pipeline at your review files.** Edit `config/settings.yaml`:
   ```yaml
   paths:
     input_folder: "D:/projects/skytrax/gandomayashi"
   ```
   This folder should contain your 14 (or any number of) per-airline
   `.csv`/`.xlsx`/`.xls` files. Filenames like `air_arabia.csv`,
   `EMIRATES.xlsx`, `Qatar-Airways.csv` are all recognized automatically;
   temporary Excel lock files starting with `~$` are ignored.

## Running the pipeline

All commands are run from the project root (the folder containing `main.py`).

```
python inspect_dataset.py
python main.py --step all
```

Individual stages (each rebuilds only what it needs):

```
python main.py --step inspect       # data_inspection_report.xlsx only
python main.py --step clean         # load + clean + text-preprocess -> processed_data/
python main.py --step text          # same as clean (text preprocessing included)
python main.py --step sentiment     # + sentiment scoring
python main.py --step aspects       # + aspect extraction -> aspect_level_reviews.xlsx
python main.py --step ratings       # rating statistics -> outputs/tables/rating_analysis.xlsx
python main.py --step travellers    # traveller-type analysis -> outputs/tables/traveller_analysis.xlsx
python main.py --step trends        # time trend analysis -> outputs/tables/time_analysis.xlsx
python main.py --step wordclouds    # word cloud images -> outputs/wordclouds/
python main.py --step visualize     # all charts -> outputs/figures/
python main.py --step export        # full pipeline + main Excel workbooks
```

Useful options (combine with any `--step`):

```
python main.py --step all --airlines "Air Arabia,Emirates"
python main.py --step all --start-date 2020-01-01 --end-date 2026-12-31
python main.py --step visualize --use-cached-data
```

`--use-cached-data` reuses `outputs/processed_data/*.parquet` instead of
re-reading and re-cleaning the raw files, which is much faster when you only
want to regenerate charts or tables after the base pipeline has already run
once.

## Output guide (`outputs/`)

```
outputs/
├── data_inspection_report.xlsx     # pre-cleaning diagnostics (inspect_dataset.py)
├── airline_text_analysis.xlsx      # the main multi-sheet workbook
├── aspect_level_reviews.xlsx       # long-format aspect-level sentiment
├── sentiment_rating_comparison.xlsx
├── processed_data/
│   ├── cleaned_reviews.parquet / .csv
│   ├── aspect_level_reviews.parquet
│   └── monthly_metrics.parquet
├── wordclouds/
│   ├── market/
│   └── <airline_slug>/             # one folder per airline
├── figures/
│   ├── airlines/<airline_slug>/    # 18 charts per airline (01_..18_..png)
│   └── comparisons/                # 14-airline comparison charts
└── tables/                         # lightweight per-step Excel exports
```

## Adding a new airline

Just drop its `.csv`/`.xlsx`/`.xls` file into the `input_folder` configured
in `config/settings.yaml`. The airline name is derived automatically from the
filename (e.g. `wizz_air_reviews.csv` -> "Wizz Air"). Nothing else needs to
change; the pipeline does not assume a fixed count of files.

## Extending the aspect lexicon

Edit `config/airline_aspects.yaml`. Each aspect has `display_name`,
`rating_column` (or `null` if it has no matching numeric rating),
`keywords`, `positive_terms` and `negative_terms`. Multi-word phrases are
always matched before single words, so adding more specific phrases
(e.g. `"seat did not recline"`) generally improves matching without any code
change.

## Editing stopwords

Add one word or phrase per line to `config/custom_stopwords.txt` (lines
starting with `#` are comments). These are combined with NLTK's base English
stopword list and with the airline names themselves (split into tokens),
which are always excluded from keyword/word-cloud analysis so results aren't
dominated by airline-name repetition.

## Changing settings

All thresholds live in `config/settings.yaml`:
- `sentiment.method`: `vader` (default), `transformer`, or `hybrid` (see below)
- `ratings.valid_min` / `valid_max`: expected rating scale (default 1-5)
- `text.minimum_comment_length`, `text.top_words_count`, etc.
- `analysis.minimum_reviews_per_airline` / `minimum_reviews_per_period`: below
  this many reviews, an airline is excluded from ranking / a period is
  flagged with a low-sample warning
- `visualization.dpi`, `figure_width`, `figure_height`, `background_color`

## Optional: Transformer / hybrid sentiment

By default sentiment uses VADER only, which needs no extra downloads. To use
a Transformer model instead (or blended with VADER via `hybrid`), uncomment
`transformers` and `torch` in `requirements.txt`, install them, and set in
`config/settings.yaml`:

```yaml
sentiment:
  method: "hybrid"   # or "transformer"
```

The Transformer model is loaded once and reused (GPU is used automatically
if `torch.cuda.is_available()`, otherwise CPU with batching). If
`transformers`/`torch` aren't installed, the pipeline logs a warning and
falls back to VADER automatically rather than crashing.

## Common errors

- **"Input folder does not exist"** — check `paths.input_folder` in
  `config/settings.yaml` points at the right location.
- **A single file fails to load** — it is logged (see `logs/airline_text_analysis.log`
  and the `errors` sheet in `data_inspection_report.xlsx`) and skipped; the
  rest of the pipeline continues normally.
- **NLTK `LookupError`** — run the NLTK download command from step 5 above
  again; some environments need the download re-run after a fresh venv.
- **Word cloud/chart missing for one airline** — usually means there wasn't
  enough text/data for that airline/aspect/sentiment combination; check the
  log for a "Failed:" line, which never stops the rest of the run.

## Tests

```
pip install pytest
pytest tests/ -v
```

## Reproducibility

`runtime.random_seed` in `config/settings.yaml` (default 42) seeds every
random operation (word cloud layout, radar chart colors, etc.), so re-running
the same input data produces the same output files.
