# Decision log

Why the architecture looks the way it does. One line per change: **what → why → what it did.**
Newest last. Diagrams: `docs/img/ingest.svg`, `docs/img/ask.svg`.

## Foundation (10-25)

| # | Change | Why | Result |
|---|---|---|---|
| 1 | Tenant folders, strict `publisher/class/medium/subject/book_edition/chNN.pdf`, allowlist, per-publisher `LICENCE_BASIS.yaml` gate | a school must be able to prove every file it processes; editions must never mix in one index | `check` rejects bad names before any work; `logs/provenance.jsonl` records file + sha256 + declared basis |
| 2 | Hybrid index: bge-m3 vectors **+** BM25, fused with RRF | NCERT questions are term-heavy ("Young's modulus", "sin–1"); dense-only retrieval misses exact terms, BM25-only misses paraphrase | both rankings contribute; this is the `ask.svg` path |
| 3 | Section-aware chunks, 220 words / 40 overlap, **printed pages carried on the chunk** | citations are the product; a chunk spanning two sections dilutes retrieval | every answer can name book, chapter and printed page |
| 4 | End-of-chapter exercises never indexed | copyright, and the tool must not hand out the book's own question sets | side benefit: exercise text stopped polluting retrieval |

## Corpus repair — most of the work (10-26 → 10-28)

| # | Change | Why | Result |
|---|---|---|---|
| 5 | bge-m3 loaded with `use_safetensors=False` | transformers also pulled a 2.2 GB duplicate of the same weights; root disk is 57 GB | never re-add that copy |
| 6 | Relaxed the OCR-needed heuristic | good pages were being dropped as garbled | pages recovered; 135 of 24k still have no usable text layer |
| 7 | Query rewritten to NCERT's printed notation (`sin inverse x` → `sin–1`) | BM25 cannot match a form the book never prints | maths lookups land |
| 8 | Figures: caption-anchored box from a low-res grey **ink render**; store page+box+caption only, crop PNG on demand | reading vector paths is hopeless (one biology micrograph = 1.6M dots); storing images costs disk we don't have | 5,054 figures at ~200 bytes each, no image files |
| 9 | Fake-bold overprint collapsed | the book prints bold by overprinting: "Figure 5.2 Figure 5.2 Figure 5.2" | also fixed heading detection, which had been leaking exercises into the index |
| 10 | Kruti Dev → Unicode, but **only** for legacy fonts in Hindi/Sanskrit books; `jQ`=रु; fonts with meaningless subset names (`TT771T00`) detected by English-share | whole-page conversion mangled the English and maths printed on Hindi pages | Hindi books became searchable without breaking their English |
| 11 | Printed page = PDF page + per-chapter offset; PDF pages cited when no offset is reliable | citations like "pp. 3–82" mixed two numbering schemes | no mixed citations |
| 12 | Zero-width joiners stripped from text **and** queries | they split Devanagari words in the tokenizer | Hindi terms match |
| 13 | `rag reindex` added | an hour of PDF extraction to test a chunking change was intolerable | 20-minute iteration; also the path that applies new repairs without re-reading PDFs |
| 14 | Corpus-wide Indic repair: per-book Latin-1 ligature vote (`Ïोत`→`स्रोत`) + dropped conjunct halves filled from corpus spelling | the same broken code means different things in different fonts, so one page can't fix itself | 194 ligature codes mapped, 964 conjuncts repaired |
| 15 | Shift-ciphered "glyph-index" fonts detected per span | `kech2` ch08 was 37/39 pages of gibberish | first version flagged 57 chapters and corrupted them (`2026`→`OMOS`, `GDP`→`dam`, `What`→`that`); now a font counts only if shifting gains common English words (`WKH`=the, `\x03RI\x03`=" of "), and mostly-lowercase words stay as written — 3 chapters flagged (kech2 ch08, tables in kech2 ch09 and legy2 ch03); c553e11 |
| 16 | BM25: zero-match chunks get **no rank**; adjacent Devanagari words also joined | a Hindi query over English books otherwise ranked every chunk by tie order and drowned the dense signal; Hindi compounds are printed both open and closed | both failure modes gone |

## Measurement, then answer quality (10-27 → 10-28)

| # | Change | Why | Result |
|---|---|---|---|
| 17 | Gold eval set: `seeds.jsonl` → `resolve_gold.py` → `eval/gold`, plus `rag eval --answers` | fine-tuning cannot be justified without a baseline, and nothing else could be compared | baseline 10-27, 68 q: hit@1 91%, hit@6 100% |
| 18 | Eval grown to 218 q across classes 9-12, 26 with an `expected_figure` | 68 questions was too easy and too narrow to steer anything | 10-28: hit@1 83.5%, hit@6 98.2% — a harder set, not a regression |
| 19 | Figures ranked by caption overlap with the question, incl. figures elsewhere in a cited chapter | the right figure was indexed but not shown | expected figure shown **26/26** |
| 20 | Copy guard relaxed: one cited statement up to 40 words may be verbatim; found by **matching the source**, not by quote marks | the 12-word guard turned "State Snell's law" into page pointers — a law reworded is a worse answer and often a wrong one | papers still never quote; `max_quote_words: 0` restores strict mode |
| 21 | Full re-ingest with all of the above (8h25m), then reindex | the repairs only reach the index through extraction | 45,286 chunks; retrieval **flat** at hit@6 98.6% — the font work bought correct *text* and captions, not better ranking |
| 22 | First answer eval on all 218 q | change 20 was unmeasured | cites gold 191, cites another page 12, "not covered" 14, copy-guarded **1** (was 3 of 68); 31 answers quote the book — the guard relaxation worked |

## Serving it (10-29 →)

| # | Change | Why | Result |
|---|---|---|---|
| 23 | Ingest parallelised per chapter, resumable, stale-vs-extractor check, one bad PDF no longer aborts the run | the 8h25m run used **1 of 12 cores** and held all 1250 chapters in RAM, writing only at the end — a crash at hour 8 lost everything | measured **2.9× on 3 workers** (205s → 71s, identical output); 12 cores should put a full ingest near an hour, and a school box ingests overnight instead of over a day |
| 24 | Figures offered from the whole retrieved set, cited passages first | the eval measured figures over all 6 retrieved hits (26/26) while `ask` only let *cited* hits contribute, so the product silently showed **13/26** | **no change — still 13/26.** Right principle, wrong diagnosis; the eval now at least measures the product path |
| 25 | Figures shown even when the answer cites nothing, and the model told to answer a drawing question with the parts to label instead of refusing | all 13 misses were "Draw a labelled diagram of X". The model has only text, honestly replied "Not covered", and that refusal suppressed the figure — the one case where the figure **is** the answer | **figure shown 13/26 → 26/26**; refusals on figure questions 13 → 5, cites gold 13 → 21 |
| 26 | A figure from a passage the answer did **not** cite must share a content word with the question | change 25 bought recall and lost precision: a stomata answer illustrated itself with "The human eye", and the eye answer with two electric circuits | stray figures gone, **26/26 recall held**, cites gold unchanged at 21 — precision bought for nothing |
| 27 | `rag serve`: one resident process, standard library only, JSON API + a plain web page, figures cropped on demand at `/figure` | every `rag ask` reloaded a 360 MB index (9 s) and the embedder (~15 s) before the model saw the question; a UI needs something to sit on | warm answers measured **5-12 s** against ~70 s cold; the ask path now lives in `query.py` so CLI, server and eval cannot drift |

| 28 | Extracted pages are left exactly as the PDF gave them (`_chunk_all` no longer writes the repaired text back) | the Indic repairs vote across the whole corpus, so the next reindex was voting on text already repaired and the evidence was gone: after 250 chapters were re-extracted it found 100 ligature codes and 250 conjuncts, and raw `Ïोत` survived in 0 files | with the write removed and the 634 Hindi/Sanskrit chapters re-extracted: 194 codes, 969 conjuncts; repairs now run in memory on every reindex (c553e11). (`khac1` `ßास` was never mappable; see Open 5) |
| 29 | Figure captions keep `caption_raw` as the evidence; `caption` is only ever derived from it | the same write-back hit captions, and it is worse there: nothing repairs a caption on read, so a broken label was permanent. Captions drive the figure ranking and every teacher-facing label | old files migrate on the next reindex; `rag figures --redo` is not needed |

| 30 | `rag figures -j N` runs through the same parallel driver as ingest | it was the last single-core path, and it is the cheap way to rebuild figure metadata (no re-embedding) | one worker function per job type, one driver |

| 31 | An answer may cite the *other* page that answers the question: a cited passage holding every anchor term the gold was resolved from is graded `cites_answering`, not `cites_other`. The anchors now stay in the gold line and one rule (`gold.py`) is shared by the resolver and the grader | the resolver keeps the three densest chunks only, but the books define a concept in several places — enthalpy on p. 29 as well as pp. 19-21, the work-energy theorem on p. 16 as well as p. 1. 8 of the 12 "wrong page" answers were citing a page that holds every anchor, i.e. answering correctly and being scored with answers about something else | re-graded over the 218-question run: **cites gold-or-answering 191 → 199 of 218 (87.6% → 91.3%)**, and the remaining `cites_other` is down to 4 real ones (recombinant DNA, Hund's rule, plate tectonics, Cold War) |

| 32 | The gold resolver picks the chapter by section heading first, then by the single passage that repeats the anchors most, then by how often the chapter returns to them; a seed naming a figure is confined to chapters that hold it; ties and anchors spread over the whole book are reported as `weak anchors` | the gold was being decided by accidents. A majority vote over the best three chunks let two weak passages outvote the best one (`Standard Meridian` landed in the practical-work book instead of "India — Location"), and when every candidate tied, the winner was whichever book sorted first (`plate tectonics` landed on a one-line mention in kegy1 ch2 instead of kegy2 ch4, the chapter about it). 8 of 218 seeds turned out to have anchors that locate nothing — `"Hund"`, `"न्यूटन"`, `"constitution"` — so their gold was luck either way | 13 golds moved, 4 to a better chapter (plate tectonics → kegy2 ch4, Standard Meridian → kegy1 ch1, PCR → lebo1 ch9 §9.3.3, matrix inverse → lemh1 ch4); 5 seeds given the book's own wording, 1 weak seed left (`शीत युद्ध`, which the Hindi edition spreads). Retrieval on the corrected gold: **hit@6 214/218 = 98.17%** (was 215/218 against the old gold) — "What was the Cold War?" is now an honest miss instead of a pass against a mention of it |

| 33 | When a draft trips the copy guard, the retry quotes the copied runs back and asks for one to stay (the statement being asked for) and the rest to be reworded, instead of a generic "stop copying" | the guard allows one quote, and "State Ohm's law" came back with the law stated **twice**, in two sources' words — 31 and 23 words, both cited, both under the 40-word limit. Two spans is two spans, so the reader got "Please read the pages cited below" instead of a correct answer. The old retry never said which words were the problem | "State Ohm's law", "State Snell's law", "What is an SN1 reaction?" and "State the first law of thermodynamics" now all answer with one quote and no guard |

### Open, in order

1. **A teacher-grade UI.** `rag serve` is the page and the JSON API it sits on; what is missing is accounts, per-school isolation at the HTTP layer, and an interface a teacher would choose to use.
2. **Answers that refuse or cite the wrong page** — the 14 "not covered" and 12 off-page of 218. Cheapest quality win left; re-measuring now on the rebuilt index.
3. **Reranker before fine-tuning.** Retrieval is 98.6% and 87.6% of answers already cite the gold page, so the remaining errors are generation, not retrieval.
4. **Figures the model can see.** It never sees an image; five "Draw X" questions can only be answered from the diagram's own labels.
5. **Two corpus faults no rule catches** (from the re-extraction): `khac1` prints `ßास` 557 times and the compound is never printed whole, so ह्रास needs a per-book override; `kech1` ch04 has a partial shift (`e[Slain the oFtet` = explain the octet) that no detector finds.
