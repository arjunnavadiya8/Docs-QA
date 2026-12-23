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
[Gemini API key](https://aistudio.google.com/apikey). A free
[Groq API key](https://console.groq.com/keys) is optional but recommended, as it provides the backup
model. Run everything from the project folder.

**1. Add your keys.** Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY` (and `GROQ_API_KEY`).

**2. Start the database, API and web page.**

```
docker compose up -d --build
```

**3. Download and index the pages.** Indexing takes up to 2 minutes on Gemini's free tier.

```
docker compose exec api python -m app.scrape
docker compose exec api python -m app.index
```

**4. Ask questions** at http://127.0.0.1:8501. Interactive API docs are at http://127.0.0.1:8000/docs.

If something doesn't work, http://127.0.0.1:8000/health shows whether the database, index and Gemini key
are in place, and `docker compose logs api` shows why a request failed.

### Other commands

| Command | What it does |
|---|---|
| `docker compose exec api python -m app.scrape --refresh` | Asks the site which pages changed. Run `app.index` afterwards |
| `docker compose exec api python -m app.search "question"` | Shows search results without an answer |
| `docker compose exec api python -m eval.run eval/test.jsonl` | Runs the evaluation (about 3 minutes) |
| `docker compose run --rm judge test` | Scores the saved answers with DeepEval (optional, needs a Groq key) |
| `docker compose down` | Stops everything. Add `-v` to delete the index too |

### Tests

The tests need Python 3.13. They make no calls to Gemini or Groq. The indexing tests use the running
Qdrant and are skipped without it.

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`. After scraping,
`python -m tests.check_real_pages` also compares the cleaned pages with the downloaded HTML.

## API

`POST /ask` with `{"question": "What is the default value of maxSurge?"}`:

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

A refusal is a normal 200 reply with `"refused": true`, no sources, and a reason: `unrelated` (nothing
similar in the index), `not_covered` (related, but the answer isn't there) or `blocked` (the model's
safety filter). Add `"include_context": true` to the request to also get the retrieved text.

`POST /ask/stream` takes the same request and sends the answer in parts, one JSON object per line. The web page uses it.

| Type | Meaning |
|---|---|
| `text` | Add `text` to the answer |
| `restart` | A later part failed the checks, so discard the text so far |
| `done` | The complete reply, with the same fields as `/ask` |
| `error` | The request failed after the answer had started |

Errors look like `{"error": {"code": "...", "message": "..."}}`:

| Status | Code | Cause |
|---|---|---|
| 422 | `invalid_input` | Missing, too short or too long question, or broken JSON |
| 503 | `database_unavailable`, `not_indexed` | Qdrant is down, or step 3 was not run |
| 503 | `llm_busy` | Models are overloaded or over quota |
| 504 | `llm_timeout` | Models took too long |
| 502 | `llm_error` | Another model failure, or no answer passed the checks |

## Design choices

| Part | Choice | Why |
|---|---|---|
| Language, API | Python, FastAPI | Good scraping libraries, and input validation built in |
| Scraping | httpx, BeautifulSoup with lxml | The pages are plain HTML, so no browser is needed |
| Embeddings | `gemini-embedding-2`, 768 dimensions | Nothing runs locally, and it reads long inputs, so large code examples fit whole |
| Database | Qdrant | One Docker command, and a simple HTTP API |
| Answers | `gemini-3.5-flash-lite` | Free tier, and accurate in our tests. `gemini-3.8-flash` was overloaded when we tried it |
| Backup model | `openai/gpt-oss-120b` on Groq | A different provider is unlikely to be overloaded at the same time |
| Web page | Streamlit | One short file that only calls the API |

**Scraping.** URLs are normalized, which finds the duplicate (`service#defining-a-service`). The broken URL
is reported and skipped. One listed URL redirects, so the page is stored under its final address and the old
one is kept as an alias. The scraper follows `robots.txt`, waits 1.5 seconds between requests and caches
pages, so a second run makes no requests.

**Cleaning.** Each page becomes a list of typed blocks (text, list, table, note, code) with their headings and
link anchor. Code text is never altered: all 179 code blocks match the pages exactly, checked with a separate
HTML parser.

**Chunking.** A chunk never crosses a section, so its source link is exact. Sections longer than about 1,800
characters are split between blocks. Code is never split and stays with the text that introduces it.
The 11 pages give 232 chunks.

**Indexing.** Chunk IDs are derived from their content. Indexing compares the wanted chunks with the stored
ones, embeds only new ones and deletes old ones last. Running it again changes nothing, and a changed page
has its old chunks replaced.

**Refusing.** This takes two steps. A loose similarity cutoff stops unrelated questions without using an LLM. It
can't do more than that: an uncovered question about Ingress scored 0.775 and a covered one about Secrets
0.777. So the model decides the rest, and must first state whether the retrieved text contains the answer.

**Checking answers.** Models sometimes break the rules, so the code checks each reply. Sources must be chunks
that were really retrieved. Every number and every word formatted as code must appear in the retrieved text or
the question. A reply that fails is discarded and another model is tried.

**Streaming.** An answer is sent sentence by sentence, and each part must pass the same checks before it is sent. The
model lists its sources before the answer, so those are checked first. Most of the wait is before a model's first
word, so if Gemini hasn't started within 6 seconds, the backup model takes over.

## Evaluation

No labeled questions came with the task, so we wrote our own, in three sets:

- `dev`: 24 covered and 12 uncovered questions, used for tuning.
- `test`: 24 covered and 12 uncovered questions, kept separate.
- `hard`: 16 covered and 8 uncovered questions with typos, comparisons, false assumptions, answers spread over two
  sections, and uncovered topics that sound covered.

A script confirms that each expected section exists and contains the expected fact. A covered question counts as
right if the answer contains the key facts and cites an expected page.

| Measure | dev | test | hard |
|---|---|---|---|
| Right page is the top result | 24/24 | 24/24 | 15/16 |
| Right section is the top result | 24/24 | 23/24 | 13/16 |
| Right section in the top 3 | 24/24 | 24/24 | 15/16 |
| Right section among the 6 results used | 24/24 | 24/24 | 16/16 |
| Covered questions answered right | 24/24 | 24/24 | 15/16 |
| Covered questions wrongly refused | 0/24 | 0/24 | 1/16 |
| Uncovered questions refused | 12/12 | 12/12 | 8/8 |
| Median time per question | 3.5 s | 3.5 s | 3.1 s |

The one failure is "Recreate or RollingUpdate: which one causes downtime?". The docs say that Recreate kills all Pods
first, but don't use the word downtime. In repeated tries it was answered about half the time.

**How far to trust this.** The sets are small, and the questions were written with the docs at hand, so expect
lower scores on new ones. Results vary a little between runs. The test set was run several times during
development, though no change was made to fix a test question.

These results are from just before streaming was added. The questions, checks and models are the same.

Full answers are in [`eval/results/`](eval/results/). To use your own questions, pass a JSON Lines file. Only the first
two fields are required:

```json
{"question": "...", "in_scope": true, "expected": ["https://kubernetes.io/docs/...#section"], "answer_has": ["25%"]}
```

**DeepEval.** The checks above look for key facts, which can miss a wrong statement in plain words. So
[DeepEval](https://github.com/confident-ai/deepeval) also scores the saved answers for faithfulness (is every
claim supported by the retrieved text?) and relevancy (does it address the question?). The judge is
`qwen/qwen3.8-27b` on Groq, which writes none of the answers. The free tier covers about 15 answers a day.

| 18 answers judged (10 hard, 8 test) | Average | Scored 0.8 or higher |
|---|---|---|
| Faithfulness | 0.99 | 18/18 |
| Relevancy | 0.94 | 16/18 |

The lower relevancy scores went to correct answers with more detail than was asked for, such as a full YAML example
after a yes or no question.

**Search method.** Keyword search was tested and left out. Over 40 questions, search by meaning put the right section first 39
times. Combined with keyword search it was 35, and keywords didn't help even with exact names such as
`allocateLoadBalancerNodePorts`.

## Known limitations

- The answer checks cover numbers and code. A wrong statement in plain words can still get through.
- The Groq backup refuses slightly less reliably. For "How do I set up an Ingress with TLS?" it sometimes
  explains TLS Secrets and says that the Ingress part is not covered.
- Answers usually take 3 to 4 seconds, but over 10 when Gemini is overloaded.
- Gemini's free tier allows 1,000 embeddings a day. A full index uses 232 and each new question uses one.
  Embeddings have no backup, so questions fail with `llm_busy` once they run out.
- Groq's free tier allows 100 requests a day per model, which limits how often the backup can help.
- On the free tier, Google may use submitted text to improve its products.
- Link addresses in the pages are dropped, and diagrams are kept only as their alt text.
- The cleaner is written for the layout of kubernetes.io.
- Each question stands alone. There is no conversation history.

## What we would improve

- Check plain-language claims before showing an answer, not only in the evaluation.
- Get a larger question set written by people who haven't seen the pages.
- Add a second embedding provider with its own index.
- Run scraping and indexing on a schedule.

## AI tools used

This project was built with [Claude Code](https://claude.com/claude-code) (Claude Opus 5.6). It wrote most of the
code, tests, evaluation questions and documentation, working step by step under the author's direction.
Gemini and Groq models are used by the service itself, as described above.
