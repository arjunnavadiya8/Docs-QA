# Kubernetes docs Q&A

A small service that scrapes a fixed set of Kubernetes documentation pages, indexes them, and answers
questions using only that content, with links to the sections it used. It refuses questions the pages
don't cover.

```
urls.txt -> scrape -> clean -> chunk -> embed (Gemini) -> Qdrant
                                                            |
web page (Streamlit) -> API (FastAPI) -> search ------------+
                                      -> answer or refuse (Gemini, Groq as backup)
                                      -> check facts and sources
```

## Setup

You need [Docker](https://docs.docker.com/get-docker/) and a free
[Gemini API key](https://aistudio.google.com/apikey). A free [Groq API key](https://console.groq.com/keys) is
optional and provides the backup model.

1. Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY` (and `GROQ_API_KEY`).

2. Start the database, API and web page:

   ```
   docker compose up -d --build
   ```

3. Download and index the pages. Indexing takes up to 2 minutes on Gemini's free tier.

   ```
   docker compose exec api python -m app.scrape
   docker compose exec api python -m app.index
   ```

4. Ask questions at http://127.0.0.1:8501. API docs are at http://127.0.0.1:8000/docs.

If something doesn't work, check http://127.0.0.1:8000/health and `docker compose logs api`.

### Other commands

| Command | What it does |
|---|---|
| `docker compose exec api python -m app.scrape --refresh` | Checks the site for changed pages. Run `app.index` afterwards |
| `docker compose exec api python -m eval.run eval/test.jsonl` | Runs the evaluation |
| `docker compose run --rm judge test` | Scores the saved answers with DeepEval (needs a Groq key) |
| `docker compose run --rm --build test` | Runs the tests. They make no calls to Gemini or Groq |
| `docker compose down` | Stops everything. Add `-v` to delete the index too |

## API

`POST /ask` with `{"question": "What is the default value of maxSurge?"}` returns:

```json
{
  "answer": "The default value of `maxSurge` is 25%. ...",
  "refused": false,
  "refusal_reason": null,
  "sources": [
    {
      "title": "Deployments",
      "section": "Writing a Deployment Spec > Strategy > Rolling Update Deployment > Max Surge",
      "url": "https://kubernetes.io/docs/concepts/workloads/controllers/deployment/#max-surge"
    }
  ],
  "context": null,
  "model": "gemini-3.5-flash-lite"
}
```

A refusal is a normal 200 reply with `"refused": true`, no sources and a reason: `unrelated` or `not_covered`.

`POST /ask/stream` takes the same request and sends the answer in parts, one JSON object per line.

Errors look like `{"error": {"code": "...", "message": "..."}}`:

| Status | Code | Cause |
|---|---|---|
| 422 | `invalid_input` | Missing, too short or too long question, or broken JSON |
| 503 | `database_unavailable`, `not_indexed` | Qdrant is down, or the pages are not indexed yet |
| 503 | `llm_busy` | Models are overloaded or over quota |
| 504 | `llm_timeout` | Models took too long |
| 502 | `llm_error` | Another model failure, or no answer passed the checks |

## Design choices

| Part | Choice | Why |
|---|---|---|
| Language, API | Python, FastAPI | Good scraping libraries, and input validation built in |
| Scraping | httpx, BeautifulSoup | The pages are plain HTML, so no browser is needed |
| Retrieval and answers | LangChain | Ready-made connections to the models and the database |
| Embeddings | `gemini-embedding-2` | Nothing runs locally, and large code examples fit whole |
| Database | Qdrant | Runs with one Docker command, and LangChain supports it |
| Answer model | `gemini-3.5-flash-lite` | Free tier, fast, and accurate in the evaluation |
| Backup model | `openai/gpt-oss-120b` on Groq | Takes over when Gemini is overloaded |
| Web page | Streamlit | One short file that only calls the API |

- **Scraping:** follows `robots.txt`, waits 1.5 seconds between requests and caches pages. Duplicate URLs are
  skipped, and broken ones are reported.
- **Cleaning:** each page becomes a list of text, list, table, note and code blocks with their headings. Code is
  kept exactly as on the page.
- **Chunking:** a chunk never crosses a section, so its source link is exact. Code is never split and stays with the
  text that introduces it.
- **Indexing:** chunk IDs come from their content. Running it again changes nothing, and a changed page has its old
  chunks replaced.
- **Refusing:** a similarity cutoff stops unrelated questions. Related but uncovered questions score as high as
  covered ones, so the model decides those from the retrieved text.
- **Checking answers:** every number and code word in an answer must appear in the retrieved text or the question,
  and sources must be chunks that were really retrieved. Otherwise the answer is discarded and another model is
  tried. Streamed answers pass the same checks sentence by sentence.
- **Search method:** by meaning only. Adding keyword search made the ranking worse (right section first for 35 of 40
  questions, against 39).

## Evaluation

The system is evaluated on 96 labeled questions in three sets:

| Set | Covered | Uncovered | Purpose |
|---|---|---|---|
| [`dev`](eval/dev.jsonl) | 24 | 12 | Tuning |
| [`test`](eval/test.jsonl) | 24 | 12 | Final check, kept separate from tuning |
| [`hard`](eval/hard.jsonl) | 16 | 8 | Typos, comparisons and false assumptions |

### Results

| Measure | dev | test | hard |
|---|---|---|---|
| Right page is the top result | 24/24 | 24/24 | 15/16 |
| Right section in the top 3 | 24/24 | 24/24 | 15/16 |
| Covered questions answered right | 24/24 | 24/24 | 15/16 |
| Covered questions wrongly refused | 0/24 | 0/24 | 1/16 |
| Uncovered questions refused | 12/12 | 12/12 | 8/8 |

An answer counts as right if it contains the key facts and cites an expected page. The one failure is "Recreate or
RollingUpdate: which one causes downtime?", which was refused because the docs don't use the word downtime.

DeepEval, with a separate model as judge, scored 18 answers from an earlier version: 0.99 for faithfulness (claims
supported by the retrieved text) and 0.94 for relevancy.

Full answers are in [`eval/results/`](eval/results/).

### Using other questions

Pass a JSON Lines file to `eval.run`. Only the first two fields are required:

```json
{"question": "...", "in_scope": true, "expected": ["https://kubernetes.io/docs/...#section"], "answer_has": ["25%"]}
```

## Known limitations

- The evaluation sets are small and were written with the docs at hand, so new questions may score lower.
- The answer checks cover numbers and code. A wrong statement in plain words can still get through.
- The backup model refuses slightly less reliably than Gemini.
- Gemini's free tier allows 1,000 embeddings a day. A full index uses 232 and each question uses one. Groq
  allows 100 requests a day per model.
- Answers can be slow when the free services are overloaded.
- The cleaner is written for the layout of kubernetes.io. Link addresses and diagrams are not kept.

## What broke

| Problem | Fix |
|---|---|
| The first Gemini model was often overloaded | Switched to Flash-Lite and added Groq as backup |
| Answers sometimes changed a number (60 instead of 600) or contained invented YAML | Numbers and code words are now checked against the retrieved text |
| Some answers were cut off in the middle of a code example | Unfinished replies are rejected and the next model is tried |
| Google rejected the 6-second limit for starting an answer, as LangChain also sent it to the server | The server gets a longer limit, and the 6 seconds apply only in the client |
| LangChain's embedding calls had no working timeout and could hang | A timeout is set on each request |
| Repeated evaluations used up Gemini's daily embedding quota | The evaluation now takes its search results from the API's replies, so each question is embedded once |

## Future improvements

- Check plain-language claims before showing an answer.
- Evaluate with more questions, written by people who haven't seen the pages.
- Add a second embedding provider as backup.
- Run scraping and indexing on a schedule.

## AI tools used

- Claude, for help with development
- Gemini and Groq, used by the service itself
