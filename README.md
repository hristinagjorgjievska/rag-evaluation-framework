# Rag Evaluation Framework 
Evaluating RAG configurations for answer accuracy, citation correctness and abstention.

---

## Pipeline overview

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `01_extract_text.py` | `data/raw/` (PDF, HTML) | `data/extracted/{doc_id}.json` + `.txt` |
| 2 | `02_find_headers.py` | `data/extracted/` | candidate headers (printed), approved by hand into `data/headers_approved.json` |
| 3 | `03_clean_text.py` | `data/extracted/`, `headers_approved.json` | `data/cleaned/{doc_id}.json` + `.txt` |
| 4a | `04a_cleaning_statistics.py` | extracted + cleaned | `results/cleaning_statistics.csv` |
| 4b | `04b_extraction_sample.py` | `chunks_600.jsonl` | sample for manual check → `results/extraction_check.csv` |
| 5 | `05_chunk.py` | `data/cleaned/` | `data/chunks/chunks_{300,600}.jsonl` |
| 6 | `06_retrieve.py` | chunks | BM25 index, dense embeddings `embeddings_{size}.npy` + `.json` |
| 7 | `07_evaluate_retrieval.py` | chunks, questions | `results/retrieval_metrics_dev_questions.csv`, `results/retrieval_per_dev_question.csv` |

## Corpus

32 English documents on data mining and machine learning, listed in `data/corpus_manifest.csv`
(id, file, title, source type, format, source, licence, redistribution).

| Source type | Documents | Format |
|---|---|---|
| slides | 13 | PDF |
| documentation (scikit-learn user guide v1.9.1) | 9 | HTML |
| lecture notes | 5 | PDF |
| research papers (Domingos 2012, Chawla et al. 2002, Breiman, Chen & Guestrin 2016) | 4 | PDF |
| book chapter (Jurafsky & Martin, SLP3 ch. 4) | 1 | PDF |

**Licences.** 23 documents are "All Rights Reserved" and 9 (scikit-learn) are BSD 3-Clause.
Only code, the manifest, the questions and the results are published; `data/raw`, `data/extracted`,
`data/cleaned` and `data/chunks` are in `.gitignore`, so no source text is redistributed.

## Steps and design decisions

### 1. Text extraction (`01_extract_text.py`)
- **PDF:** PyMuPDF `page.get_text("blocks")`; only text blocks are kept (image blocks are dropped);
  blocks are joined with a blank line so paragraph boundaries survive for chunking.
- **Slides use `sort=True`** (blocks sorted by position). Without it the reading order of some slides
  was wrong, e.g. in D08 slide footers appeared in the middle of formulas.
- **HTML:** only the `<article>` element is used (navigation and sidebars dropped); `script`, `style`
  and the "¶" header links are removed; a newline is added after block elements.
  An HTML page is stored as a single "page".
- Output keeps a list of pages per document, so page numbers can be recovered later.

### 2. Repeated headers and footers (`02_find_headers.py`)
- Semi-automatic: a line is a candidate if it appears among the first/last 4 non-empty lines of
  at least 40% of the pages (documents with ≥ 5 pages), with digits replaced by `NUMBER`
  so "Page 3" and "Page 4" count as the same line.
- Candidates were **checked by hand** and only approved ones were saved in `headers_approved.json`
  (21 documents). Manual approval avoids deleting real content that happens to repeat.

### 3. Cleaning (`03_clean_text.py`)
- Unicode NFKC normalisation (ligatures such as "ﬁ" → "fi").
- Approved headers are removed only from the first/last 4 lines of a page.
- **Hyphenation:** `word-\nword` is joined only if the joined word exists in the corpus vocabulary;
  otherwise the hyphen is kept (e.g. "K-\nmeans"). PyMuPDF's `TEXT_DEHYPHENATE` flag had no effect on these files.
- **Noise:** removes private-use Unicode characters (icon fonts), table-of-contents lines with dot
  leaders, and lines with no letter, digit or math symbol. Blank lines are kept.
- Effect (`results/cleaning_statistics.csv`): 4.5% of words removed overall
  (slides 9.2%, lecture notes 9.9%, documentation 0.0%).

### 4. Extraction quality check (`04a`, `04b`, `results/extraction_check.csv`)
- 2 random chunks per document from `chunks_600` (seed 42), 64 chunks in total, compared by hand
  with the original. High-severity cases were verified against the rendered PDF page.
- Result: 23 chunks without problems; issues found: formulas (12), encoding (8), section (6),
  tables (3), reading order (3), figures (3), plot axis numbers (3), margin notes (1), other (2).
  Severity: 17 high, 14 medium, 10 low.
- **Consequence for the questions:** no question relies on evidence from a high-severity place,
  because formulas, tables and figures are not reliably preserved in the cleaned text.

### 5. Chunking (`05_chunk.py`)
- LangChain `RecursiveCharacterTextSplitter.from_huggingface_tokenizer` with the **BGE-M3 tokenizer**,
  so chunk size is measured in the same tokens the embedding model uses.
- Two sizes: **300 and 600 tokens** → 1384 and 650 chunks. **Overlap 0**, so every piece of text is in
  exactly one chunk (a fair comparison between sizes); the cost is that evidence can be split across chunks.
- Metadata per chunk: `chunk_id`, `doc_id`, `title`, `page_start`, `page_end`, `section`, `text`.
  Pages come from character offsets of the chunk in the document (`text.find(chunk, last)` + `bisect`);
  a chunk that crosses a page break keeps both pages.
- `section`: for slides, the first line of the slide; otherwise the last numbered heading
  (1–19, optional dotted sub-numbers, capital letter) before the chunk.
- Tokenizer version pinned: `BAAI/bge-m3`, revision `5617a9f61b028005a4858fdac845db406aefb181`.

### 6. Retrieval (`06_retrieve.py`)
- **BM25:** `rank_bm25.BM25Okapi`, lowercase `\w+` tokens, no stemming or stop-word removal.
- **Dense:** BGE-M3 (same pinned revision), normalised embeddings, cosine similarity as dot product.
- **Embedding cache check:** next to `embeddings_{size}.npy` a `embeddings_{size}.json` stores the model
  name, revision, number of chunks and a SHA-256 hash of all chunk texts. If anything differs,
  embeddings are recomputed, so cached vectors always match the current chunks and model.
- BM25 and dense scores are on different scales and are never compared directly.

### 7. Retrieval evaluation (`07_evaluate_retrieval.py`)
- **Evidence matching is chunking-independent:** a chunk contains evidence *i* if it is from `doc_i`
  and `rapidfuzz.partial_ratio(quote_i, chunk) ≥ 90` after NFKC, whitespace and lower-case normalisation.
- Sanity check: every quote must be found in some chunk of each size (otherwise "Evidence not found").
- Metrics per question, for size ∈ {300, 600}, method ∈ {BM25, dense}, k ∈ {3, 5, 10}:
  - `hit_any` = 1 if at least one required evidence is in the top-k;
  - `hit_all` = 1 if all required evidence is in the top-k (differs from `hit_any` only for multi-evidence questions);
  - `rr` = 1 / rank of the first relevant chunk (0 if none); mean = MRR;
  - `precision` = relevant chunks in top-k / k.
- Per-question rows also store the retrieved chunk ids in order and their scores.
- Configurations are compared on the **dev** set only.

## Questions

| Set | File | Size | Use |
|---|---|---|---|
| pilot | `questions.csv` | 20 (15 answerable, 5 not) | testing the pipeline only, no reported results |
| dev | `dev_questions.csv` | 30 (22 answerable, 8 not) | choosing configurations |

- Columns: `q_id, question, answer, answerable, type`, up to two evidence slots `doc_i, page_i, quote_i`;
  the pilot set also has `section_i` and `note`.
- Types — pilot: factual, multi, complex, ambiguous, near_miss, out_of_corpus;
  dev: factual, paraphrase, numeric, multi, near_miss, out_of_corpus.
- Unanswerable questions are either `out_of_corpus` (topic not in the corpus) or `near_miss`
  (looks relevant, but the specific answer is not in the corpus).
- Every quote was checked to exist in the **cleaned** text, not only in the original PDF.

## Results

Retrieval on dev (22 answerable questions), `results/retrieval_metrics_dev_questions.csv`:
600-token chunks beat 300 in every setting; at 600, BM25 (k=5: hit_any 0.73, hit_all 0.68, MRR 0.53)
beats dense (0.59 / 0.55 / 0.40). Paraphrased questions are the weakest. T21 is never retrieved.

## Reproducibility
- Python 3.14.7; packages pinned in `requirements.txt`.
- BGE-M3 revision pinned; random seed 42 for the extraction sample.
- Run order: `01 → 02 (approve headers) → 03 → 04a → 05 → 04b → 06 → 07`.

## Limitations
- Formulas, tables and figures are poorly preserved by PyMuPDF text extraction.
- Overlap 0 can split evidence between chunks.
- BM25 without stemming; small dev set (one question ≈ 0.045 of a metric).
