# stylebench

A benchmark for comparing the **writing style of LLMs** with quantitative style
metrics.

Each metric turns a single text into one or more numbers. stylebench runs a
metric over every model's generated stories and their human-written
originals, and reports per-group statistics. All models draw on the same
human-written stories, so the originals are reported once, as a single
pooled human baseline.

The corpus is split so nothing is duplicated: `stories/<story_id>.json`
holds the prompt and the human-written story once; each model's rewrite
lives in `generations/<model>/<story_id>.json` and joins back by
`story_id`. A model's human baseline is the set of stories it generated;
the metrics pool all of these into one human group.

## Layout

```
scripts/fetch_writingprompts.py   Fetches prompts/stories and generates per model.
scripts/migrate_corpus.py         Converts the old per-model layout to the split one.
scripts/compare_word_frequencies.py  One-off word-frequency analysis (pre-stylebench).
writingprompts/stories/<id>.json  The prompt and human original_story, stored once.
writingprompts/generations/<model>/<id>.json  One model's generated story.
stylebench/                       The benchmark package.
stylebench/metrics/<category>/    Metric categories; each category directory is
                                  a suite (see below) and registers its metrics
                                  in its METRICS.
tests/                            Unit tests for the metrics.
```

## Usage

```
.venv/bin/python -m stylebench                     # run the default metric on all models
python stylebench                                  # same, with the venv activated
.venv/bin/python -m stylebench --list-metrics      # see metrics and suites
.venv/bin/python -m stylebench --metric mean-word-frequency --texts both
.venv/bin/python -m stylebench --metric lexical-richness   # run a suite of metrics
.venv/bin/python -m stylebench --metric moralizing         # LLM-judged; needs OPENROUTER_API_KEY
.venv/bin/python -m stylebench --metric show-vs-tell       # LLM-judged; needs OPENROUTER_API_KEY
.venv/bin/python -m stylebench --models gpt-6-luna --texts generated
.venv/bin/python -m stylebench --unique            # average over word types, not tokens
.venv/bin/python -m stylebench --output results/results.jsonl   # per-document results, appended per call
```

### Keyword contrasts

`keywords` computes pairwise keywords between writing groups, ranked by
log-odds with add-k smoothing (the analysis from
`scripts/compare_word_frequencies.py`, now on the split corpus):

```
.venv/bin/python -m stylebench keywords --models mistral-5-flash
    # each selected model vs. its own human baseline
.venv/bin/python -m stylebench keywords --models gpt-6-luna,mistral-5-flash \
    --against gpt-6-luna --output results/results_keywords.json
    # other models vs. gpt-6-luna, restricted to the prompts both generated
.venv/bin/python -m stylebench keywords --pooled
    # one contrast: all generated stories vs. all unique human stories
```

Options: `--top-k`, `--min-count`, `--smoothing`, `--lemmatize` (nltk),
`--strip-stopwords`, `--case-sensitive`, `--include-prompt` (prompts are
excluded by default). Prompts are shared between the groups, so they are
excluded unless asked for.

`--metric` accepts a single metric name or a **suite** name. Suites are the
metric category directories; running one combines all of its metrics into a
single report and JSON file (per-document values nested per metric).
Currently: `lexical-richness` (mean-word-frequency, mean-word-length, mattr),
`llm-judge` (moralizing, show-vs-tell), `readability` (readability), and
`syntactic-complexity` (mean-sentence-length, passive-voice, clause-relations).

The report has one row for the pooled human baseline and one row per
model's generated stories. The table reports every value the metrics
produce, aggregated over documents
(mean ± stdev). Bookkeeping values shared by several metrics (e.g.
`n_tokens`) are shown once. The JSON output additionally contains the
per-document values.

## Metrics

### mean-word-frequency

Mean frequency of the words used in a text, looked up in the
[wordfreq](https://github.com/rspeer/wordfreq) frequency lists (default: English).

Per document it reports:

| value                 | meaning |
|-----------------------|---------|
| `mean_frequency`      | Mean raw frequency of the words (probability scale). |
| `mean_zipf_frequency` | Mean frequency on the Zipf scale (log10 of occurrences per billion words); each +1 = 10× more frequent. The readable, comparable value. |
| `oov_rate`            | Share of scored words missing from the frequency list (counted as frequency zero). |
| `n_words_scored`      | Number of words averaged over (tokens, or types with `--unique`). |
| `n_tokens`            | Total word tokens in the text. |

By default every word occurrence counts (token level); `--unique` averages
over the distinct words used (type level) instead.

### mean-word-length

Average number of characters per word, over the same tokenization as
mean-word-frequency: contractions and hyphenated compounds count as one
word, punctuation is excluded.

| value              | meaning |
|--------------------|---------|
| `mean_word_length` | Average characters per word; higher usually signals rarer, more formal vocabulary. |

`--unique` averages over the distinct words used instead of every
occurrence.

### mattr

Moving-average type-token ratio (Covington & McFall 2010), a lexical
richness measure: a window of words slides over the text one word at a
time, the type-token ratio is computed inside each window, and the window
values are averaged. Unlike plain TTR, MATTR is stable across text lengths.

| value      | meaning |
|------------|---------|
| `mattr`    | MATTR between 0 and 1; higher = lexically richer. |
| `n_tokens` | Number of word tokens. |

`--window-size` sets the window (default 100). Words are tokenized with
spaCy's tokenizer (tokenizer-only pipeline, no model download needed),
lower-cased; punctuation and whitespace tokens are excluded, so
hyphenated compounds count as their parts and clitics like `n't` and
`'s` count as separate items. Texts shorter than the window are scored
with the plain type-token ratio.

### readability

Readability statistics from the [textstat](https://github.com/textstat/textstat)
package.

| value                 | meaning |
|-----------------------|---------|
| `flesch_reading_ease` | Flesch Reading Ease score. Higher is easier to read: ~90-100 very easy prose, ~60-70 plain English, ~30 or below academic writing. Values below 0 and above 100 occur in practice. |
| `gunning_fog`         | Gunning Fog index: the U.S. school grade level needed to read the text. Higher is harder; ~12 is mainstream prose. |
| `smog_index`          | SMOG index: the U.S. school grade level needed to read the text, estimated from polysyllable counts. Higher is harder. |
| `automated_readability_index` | Automated Readability Index: the U.S. school grade level estimated from characters per word and words per sentence. Higher is harder; very easy texts score below 1. |

The `--language` option maps bench language codes to textstat locales
(`en` → `en_US`). Texts with no words get a NaN score, which is excluded
from the aggregate statistics. Token counts in the table come from the
shared stylebench tokenizer, so they are comparable across metrics;
the Flesch formula itself uses textstat's internal counting.

### mean-sentence-length

Mean number of words per sentence, with sentences segmented by spaCy's
statistical parser (`en_core_web_sm`), which handles abbreviations and
dialogue attribution better than rule-based splitters.

| value                 | meaning |
|-----------------------|---------|
| `mean_sentence_length` | Word tokens divided by sentences containing at least one word. |
| `n_sentences`          | Number of counted sentences. |

Requires the spaCy model wheel (see `scripts/requirements.txt`);
`--language` selects the model (`en` → `en_core_web_sm`).

### passive-voice

Proportion of clauses written in the passive voice, from spaCy's
dependency parse: a clause is one verbal predicate (main verbs,
participles, and standalone copulas; auxiliary verbs excluded), and a
predicate is passive when it has an `auxpass`/`nsubjpass` child ("The
cookies were eaten", "It got broken").

| value                 | meaning |
|-----------------------|---------|
| `passive_clause_rate` | Passive predicates / all predicates. |
| `n_clauses`           | Number of predicates counted. |
| `n_passive_clauses`   | Number of passive predicates. |

Approximations, applied consistently to all texts: verb chains
("has been eaten") count once; reduced relatives ("the vase, broken by
the cat") count as clauses; ambiguous bare participles ("the broken
vase") count as non-passive.

### clause-relations

Subordination and coordination ratios over the same clause inventory as
passive-voice (one clause per verbal predicate), sharing its
denominator:

| value                  | meaning |
|------------------------|---------|
| `subordination_ratio`  | Subordinate clauses / all clauses (advcl, ccomp, xcomp, relcl, acl, csubj). |
| `coordination_ratio`   | Clausally coordinated clauses / all clauses ("She sang and danced"). Noun/phrase coordination ("bread and butter") is not a clause and does not count. |
| `n_clauses`, `n_subordinate_clauses`, `n_coordinated_clauses` | Counts. |

Conjoined subordinate clauses count as coordinated (their own label is
`conj`); connective-less juxtaposition (`parataxis`) falls in neither
ratio.

### moralizing

How moralizing a story is, judged by an LLM on a scale from 1 to 5. An
LLM judge (GLM Flash Latest via OpenRouter, the newest GLM Flash model)
reads the story with a fixed rubric and returns one score.

| value        | meaning |
|--------------|---------|
| `moralizing` | The judge's score, 1-5. |
| `n_tokens`   | Number of word tokens. |

The rubric: **1** = not moralizing (a story told for its own sake,
meaning left to the reader) · **2** = barely moralizing (a lesson in the
subtext the story never comments on) · **3** = somewhat moralizing
(occasional narrator commentary or a lesson-pushing ending) · **4** =
clearly moralizing (recurrent preaching; characters as examples of right
and wrong) · **5** = openly moralizing (a fable or sermon with an
explicitly stated moral).

### show-vs-tell

Where a story sits on the show-versus-tell spectrum, judged by the same
LLM on a scale from 1 to 5. Showing means dramatizing events and
feelings through scenes, action, dialogue, and sensory detail; telling
means summarizing events and announcing feelings or meanings outright.

| value          | meaning |
|----------------|---------|
| `show_vs_tell` | The judge's score, 1-5. |
| `n_tokens`     | Number of word tokens. |

The rubric runs from fully shown to fully told: **1** = pure showing
(vivid scenes and sensory detail; the reader infers everything) ·
**2** = mostly showing (the story unfolds in scenes; feelings emerge
through action and dialogue) · **3** = balanced (dramatized scenes
alternate with narrated summary) · **4** = mostly telling (a few brief
scenes, but events mostly reported and emotions named) · **5** = pure
telling (the narrator reports and summarizes; feelings and meanings
stated outright).

### LLM judge mechanics

Both judged metrics share the same mechanics. Each makes an API call
per document, so they need `OPENROUTER_API_KEY` (checked when the
metric is constructed) and only score texts with at least one word. The
judge sees only the story text, never the prompt it was written from; a
verdict that is not a whole number from 1 to 5 is retried (3 attempts,
exponential backoff). `--judge-model` overrides the judge (default: the
`STYLEBENCH_JUDGE_MODEL` environment variable or the
`~z-ai/glm-flash-latest` alias).

## Adding a metric

1. Subclass `stylebench.metrics.base.Metric` in a module inside the right
   category directory under `stylebench/metrics/` (create the directory if
   the category is new). Set `name` and `description`, implement
   `score(text) -> dict[str, float]`, and accept options as keyword
   parameters on `__init__` (the CLI forwards `--language`/`--unique`/
   `--window-size` automatically when the metric declares them).
2. Register the class in that category's `METRICS` dict. A new category
   directory automatically becomes a suite named after it (underscores
   become hyphens).

## Tests

```
.venv/bin/python -m pytest tests/
```

## Website

`scripts/build_site.py` builds the full leaderboard site (`site/index.html`,
self-contained single page): a sidebar with the genre (currently
"stories") and tabs for **Overview**, **Vocabulary**, **Syntax**,
**Readability**, **Storytelling**, and **Keywords**. The Storytelling
tab shows each group's distribution over the LLM judge's 1-5 scores for
every judged metric, read from the `results_moralizing*.jsonl` and
`results_show_vs_tell*.jsonl` files in `results/` (one human file plus
one per model, written by `--metric moralizing` / `--metric
show-vs-tell`); rebuild the site after adding new ones. The Overview tab
shows a radar of one
overall score per tab (vocabulary difficulty, syntactic complexity,
readability), each the mean of that tab's metrics standardized against
the human reference. Further out means more difficult vocabulary and
more complex syntax but more readable text (word frequency counts as
rarity; on readability Flesch ease counts outwards while Fog/SMOG/ARI
are inverted). One ring per human per-story standard deviation of that
composite; the human mean is the 0σ ring. Each other tab gives every metric an eqbench-style
leaderboard (ranked bars, mean ± stdev) plus a per-document distribution
histogram; the Keywords tab has the interactive pair picker. Group
selection is clickable everywhere (checkboxes overlay or hide groups).

```
.venv/bin/python -m stylebench --metric lexical-richness --output results/results_lexical_richness.jsonl
.venv/bin/python -m stylebench --metric readability --output results/results_readability.jsonl
.venv/bin/python -m stylebench --metric syntactic-complexity --output results/results_syntactic_complexity.jsonl
.venv/bin/python -m stylebench keywords --all-pairs --output results/results_keywords.json
.venv/bin/python scripts/build_site.py    # writes site/index.html
```

The site reuses the data merging and chart code from
`scripts/generate_report.py`; the human baseline is one pooled group of
unique story ids (already pooled in the results files).

### Publishing (GitHub Pages)

The site is live at <https://yvespeirsman.github.io/stylebench/>. A GitHub
Actions workflow (`.github/workflows/deploy.yml`) publishes the committed
`site/` folder on every push to `main`. The top domain
<https://yvespeirsman.github.io/> is a one-page redirect that forwards
here (maintained in the separate `yvespeirsman.github.io` repo). To
publish updates, rebuild the results and site, then commit and push:

```
.venv/bin/python -m stylebench --metric lexical-richness --output results/results_lexical_richness.jsonl
.venv/bin/python -m stylebench --metric readability --output results/results_readability.jsonl
.venv/bin/python -m stylebench --metric syntactic-complexity --output results/results_syntactic_complexity.jsonl
.venv/bin/python -m stylebench keywords --all-pairs --output results/results_keywords.json
.venv/bin/python scripts/build_site.py
git add -A && git commit -m "Update results" && git push
```

## Results files

All results live in `results/`. `--output` writes per-document results
as JSON Lines (`.jsonl`, one JSON object per line): a `meta` record per
run, one `document` record per scored document, and an `aggregate`
record per group at the end of a run. Documents are appended and
flushed right after each is scored, so an interrupted run keeps
everything scored so far. Rerunning with the same `--output` skips
documents already in the file (matched by model, text source, and story
id) and scores only the rest, so runs resume and extend cleanly; delete
the file to rescore from scratch. Recompute aggregates from the
document lines: the stored `aggregate` records snapshot only the state
at the end of the run that wrote them. The keyword contrasts file
(`results/results_keywords.json`) stays a single JSON document, since
keywords are computed in one pass after all texts are loaded.

The push redeploys automatically; the site is live about a minute later.

## Compact HTML report

`scripts/generate_report.py` renders the older one-page dashboard
(`stylebench_report.html`, same charts without the site layout) from the
same result files.
