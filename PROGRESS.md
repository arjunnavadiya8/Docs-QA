# Progress log

What has been built, why, and what changed along the way. Newest phase last.

## Status

| Phase | State |
|---|---|
| 1. Setup | Done and checked in Docker |
| 2. Scrape and clean | Done and checked |
| 3. Chunk and index | Done and checked |
| 4. Search and answer API | Done and checked |
| 5. Evaluation | Done |
| 6. Web page (Streamlit) | Done |
| 7. README, GitHub and video | README, clean-machine test and GitHub done. Video to do |

## How to run what exists (Windows)

    py -3.13 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements-dev.txt
    .venv\Scripts\python -m app.scrape              # download and clean
    .venv\Scripts\python -m app.scrape --refresh    # ask the site for changes
    docker compose up -d --build                    # start Qdrant, the API and the web page
    .venv\Scripts\python -m app.index               # store the pages in Qdrant
    .venv\Scripts\python -m app.search "question"   # try a search
    .venv\Scripts\python -m pytest                  # tests

    .venv\Scripts\python -m eval.run eval/test.jsonl    # measure quality (about 3 minutes)
    .venv\Scripts\python -m tests.check_labels           # check the questions against the docs

With Docker running, open the web page at http://127.0.0.1:8501. The API can also be tried directly
at http://127.0.0.1:8000/docs (open `/ask`, then "Try it out").
After changing code, run `docker compose up -d --build` again.
    .venv\Scripts\python -m tests.check_real_pages  # compare output with the real pages

## Decisions

| Decision | Reason |
|---|---|
| Gemini for embeddings and answers | One API key, and no model runs on this computer |
| `gemini-3.5-flash-lite` answers | The larger `gemini-3.8-flash` was overloaded when tested |
| Groq (`openai/gpt-oss-120b`) is the backup | A second company is unlikely to be down at the same time. Without a Groq key, `gemini-3.8-flash` is the backup |
| Search by meaning only, no keyword search | Measured in phase 5: keywords made the ranking worse |
| Qdrant as the database | Runs with one Docker command and has a simple HTTP interface |
| Call Qdrant over plain HTTP, not its Python package | Windows blocks a file that package needs (see Problems) |
| We write the labeled questions | The brief mentions a provided file, but none was received |

## Phase 1: Setup

| File | Purpose |
|---|---|
| `urls.txt` | The 13 URLs from the brief |
| `app/config.py` | All settings; reads the API key from `.env` |
| `app/api.py` | The API. So far only `/health`, which reports whether Qdrant and the key are available |
| `Dockerfile`, `docker-compose.yml` | Start Qdrant and the API together |
| `requirements.txt`, `requirements-dev.txt` | Pinned packages; the second adds the test tool |
| `.env.example` | Template for `.env` |
| `.gitignore` | Keeps `.env` and downloaded data out of GitHub |

A local git repository was created. The code was published at the end of the project.

## Phase 2: Scrape and clean

**`app/scraper.py` downloads the pages.**
- Makes URLs comparable, so `service#defining-a-service` is recognised as a duplicate of `service/`.
- Reads `robots.txt` first and waits at least 1.5 seconds between requests.
- Saves raw HTML in `data/raw/` and does not download it again. 404s are remembered too.
- Retries temporary errors up to 3 times.
- Stores a redirected page under its final address and keeps the old address as an alias.

**`app/cleaner.py` turns each page into blocks.**
- Block types: text, list, table, note and code, each with its headings and link anchor.
- Removes menus, breadcrumbs, the feedback form, copy buttons and scripts.
- Never alters code text.
- Fingerprints only the cleaned content, so a menu change does not look like a page change.

**`app/scrape.py`** is the command that runs both and prints a report. Results go to `data/pages/`.

### Results

- 13 URLs: 1 duplicate skipped, 1 broken (404) skipped, 1 redirect followed, 11 pages saved.
- A second run made 0 requests.
- All 179 code blocks match the pages exactly, checked with a different HTML parser.
- No text from the content area was lost and no known clutter remained.
- 19 unit tests passed at the end of this phase.

## Phase 3: Chunk and index

**`app/chunker.py` splits pages into chunks.**
- A chunk never mixes two sections, so its source link is always exact.
- Long sections are split at about 1,800 characters. Most sections fit in one chunk.
- Code is never split, and stays with the sentence that introduces it.
- Long tables repeat their header row in each part.

**`app/gemini.py` gets embeddings from Gemini.** An embedding is a list of numbers that
represents meaning. It waits and retries when Gemini's rate limit is reached.

**`app/store.py` talks to Qdrant**, and **`app/search.py`** is a command for trying a search.

(This phase first included a keyword search, `app/keywords.py`. Phase 5 removed it.)

**`app/index.py` keeps the database up to date.**
- Each chunk's ID comes from its content, so the same chunk always gets the same ID.
- Only new or changed chunks are sent to Gemini, which saves quota.
- Old chunks are deleted last. If Gemini fails halfway, the previous index still works.

Changes to phase 2: a page that disappears from the site or from `urls.txt` is now removed
from `data/pages/`, and so from the index at the next run.

### Results

- 11 pages became 232 chunks. All code blocks are whole.
- A second run added 0, deleted 0 and left 232 unchanged.
- Tests against a real Qdrant show that a changed page has only its old chunks replaced.
- In a quick look at 7 questions the docs cover, the right section was in the top 3 each time.
  This is not the real evaluation, which is phase 5.
- 33 tests pass.

### Seen for phase 4

Search always returns something, even for topics the docs don't cover, so refusing must be
decided by reading the text and not only by the search score. Some topics are partly covered:
the Deployment page shows `kubectl autoscale` but does not explain autoscaling in full. The
right answer there is what the docs do say, not a refusal.

## Phase 4: Answer questions through the API

**`app/answer.py` answers or refuses.** The steps for each question:
1. Turn the question into an embedding.
2. If nothing stored is even loosely similar (score under 0.60), refuse without using the LLM.
3. Otherwise, take the 6 best chunks and give them to Gemini with strict rules: use only this
   text, and say so if the answer isn't there.
4. Check the reply. Answers that are cut off, or contain numbers or code not found
   in the retrieved text, are rejected and another model is tried (see After phase 6). Source numbers that Gemini made up are dropped, and an answer with no valid
   source is never shown. Each section is listed once.

Both refusal steps are needed. In a test, an uncovered question about Ingress scored 0.775 and a
covered one about Secrets scored 0.777, so the score alone cannot tell them apart.

**`app/api.py` provides `POST /ask`.** Send `{"question": "..."}`. The reply has `answer`,
`refused`, `refusal_reason`, `sources` (page title, section, link) and `model` (which one decided).

| Situation | Status | Signal |
|---|---|---|
| Answered | 200 | `refused: false` with sources |
| Unrelated question | 200 | `refused: true`, reason `unrelated` |
| Related but not in the docs | 200 | `refused: true`, reason `not_covered` |
| Gemini's safety filter blocked it | 200 | `refused: true`, reason `blocked` |
| Bad input | 422 | `invalid_input` |
| Database down, or not indexed yet | 503 | `database_unavailable`, `not_indexed` |
| Gemini busy or over quota | 503 | `llm_busy` |
| Gemini too slow | 504 | `llm_timeout` |
| Other Gemini failure | 502 | `llm_error` |

### Results

- 16 live questions: 8 covered ones answered with sources, 8 uncovered or unrelated ones refused.
  Each took 1 to 5 seconds. This is a first check, not the evaluation.
- Stopping Qdrant gave a clear 503, and the API recovered by itself once it was back.
- Gemini failures were tested with simulated errors, not real ones.
- 54 tests pass.

## Phase 5: Evaluation

**`eval/run.py` measures quality.** It checks whether search finds the right page and section,
then sends every question to the real API and grades the replies. It lists every failure and
saves the full answers in `eval/results/`. `--resume` continues an interrupted run. It also
accepts any other question file in the same format, described at the top of the script.

| Question file | Contents |
|---|---|
| `eval/dev.jsonl` | 24 covered + 12 uncovered. Used while tuning |
| `eval/test.jsonl` | 24 covered + 12 uncovered. Not used for tuning |
| `eval/exact_names.jsonl` | 16 rare names such as `allocateLoadBalancerNodePorts`. Search only |

We wrote these questions ourselves. `tests/check_labels.py` confirms that each expected section
exists and contains the expected fact.

### Results at the end of phase 5

The latest numbers are under "After phase 6".

| Measure | dev | test |
|---|---|---|
| Right page is the first result | 24/24 | 24/24 |
| Right section is the first result | 24/24 | 23/24 |
| Right section in the top 3 | 24/24 | 24/24 |
| Covered questions answered right | 23/24 | 24/24 |
| Covered questions wrongly refused | 0/24 | 0/24 |
| Uncovered questions refused | 12/12 | 12/12 |

- The dev miss: "How do I pull images from a private registry?" got a correct but thin answer
  that never names `imagePullSecrets`.
- The test set was run twice. The first run scored the same. After it, the cut-off fix below was
  made because of a *dev* failure, and both sets were rerun. No test question led to a change.
- All 24 test answers from the first run were also read by hand (by the AI assistant) and
  agreed with the docs.

### What the evaluation changed

- **Keyword search was removed.** Over 40 questions, search by meaning put the right section first
  39 times, and combined search 35 times. Keywords did not even help with exact names.
- **Refusals are stricter.** The model must first write down what is asked and whether the text
  states it. This helps with questions where the docs only cover a side detail.
- **6 chunks are sent instead of 8**, since the right section was always in the top 3.

### How far to trust these numbers

- The sets are small, and the questions were written by someone who could see the docs. Expect lower
  scores on the reviewers' questions.
- Answers vary a little between runs.
- Grading looks for key facts, so it can miss a badly worded or incomplete answer.

## Phase 6: Web page

**`ui/app.py`** is one page with a question box. It shows one of three things:
- the answer, with links to its sources
- a yellow "Question refused" box
- a red box with the error message, for example when the API is not running

It only calls `POST /ask` and displays the reply, so no answering logic is repeated. It has its own
folder, package list and container, and never receives the API keys.

`tests/test_ui.py` checks each of these cases with a fake API. In total, 61 tests pass.

## After phase 6: Longer, faster and safer answers

You reported that answers were too short and slow.

**Length.** The instructions asked for "concise" answers. They now ask for a direct answer followed
by the relevant details. "What is a Pod?" gives about 130 words. Simple facts stay short, because
padding them would mean adding things the docs don't say.

**Speed.** Nearly all the time is Gemini writing the answer; the database takes 0.05 seconds.
- Connections to Gemini and Groq stay open between questions.
- If Gemini is busy, Groq is tried at once instead of waiting and retrying.
- A model gets at most 15 seconds before the next one is tried, instead of 20.

**A more serious problem found while checking this.** Two kinds of made-up details got through:
- Gemini once said `progressDeadlineSeconds` defaults to 60. The docs say 600.
- Groq wrote its own YAML example, with parts that are not in the docs.

**`app/grounding.py`** now checks every answer. Each number, and each word formatted as code, must
appear in the retrieved text or the question. If not, the answer is rejected and the next model is
tried: Gemini, then Groq, then Gemini again. If all fail, the user gets an error, not a wrong answer.
On 48 saved answers it rejected exactly the 3 with made-up details and none of the others.

### Results after these changes

| Measure | dev | test |
|---|---|---|
| Covered questions answered right | 24/24 | 24/24 |
| Covered questions wrongly refused | 0/24 | 0/24 |
| Uncovered questions refused | 12/12 | 12/12 |
| Time per question, median | 3.1 s | 3.8 s |
| Time per question, slowest | 12.2 s | 13.9 s |

Search did not change. During the run Gemini was often overloaded, and Groq answered 14 of the 72
questions. The run just before the check was added scored 23/24 on both sets. The test set has now
been run four times, so it is no longer a fully fresh test.

**Changes made after that run.** The fact check was made stricter for small numbers and version
numbers, references such as "(excerpt 2)" are removed from answers, and repeated questions reuse
their embedding. These are covered by unit tests and an offline check of the 48 saved answers, where
47 passed a harsher version of the check. The final results are in the next section.

73 tests pass.

## Improvements after reviewing the brief

- **Section names.** Sources from the text above a page's first heading had an empty section. They now say
  "Introduction".
- **Harder questions.** `eval/hard.jsonl` has 16 covered and 8 uncovered questions: typos, comparisons, two
  sections at once, false assumptions, and uncovered topics that sound covered.
- **DeepEval.** `eval/judge.py` has another AI model score the saved answers for faithfulness and relevancy.
  It runs in its own container, because Windows blocks a file it needs. In a trial it gave a correct answer
  1.00 and a false one 0.00.
- **API.** `"include_context": true` returns the retrieved text, which DeepEval needs.

75 tests pass.

### Final results

| Measure | dev | test | hard |
|---|---|---|---|
| Covered questions answered right | 24/24 | 24/24 | 15/16 |
| Uncovered questions refused | 12/12 | 12/12 | 8/8 |
| Right section in the top 3 | 24/24 | 24/24 | 15/16 |

- The one miss, "Recreate or RollingUpdate: which one causes downtime?", was refused because the docs never use the
  word downtime. The model may now draw conclusions that follow directly from the text, and it answers this
  about half the time.
- DeepEval judged 18 answers: faithfulness 0.99, relevancy 0.94. It lowers relevancy when an answer gives more
  detail than was asked for, which is a side effect of making answers longer.

### Clean-machine test

A copy of only the files that will be published, with an empty database and no cached pages, worked by following
the README: start, scrape (11 pages), index (232 chunks in 22 seconds), index again (no changes), answer, refuse.
Before indexing, the API correctly said that the documentation was not indexed yet.

## Streaming

Answers now appear sentence by sentence on the web page.

- **`POST /ask/stream`** sends the answer in parts. `/ask` still returns it all at once. Both use the same code.
- **Nothing unchecked is shown.** Each sentence must pass the number and code check before it is sent. If a later
  sentence fails, the page clears the text and another model starts over.
- **Faster switch to the backup.** Tests showed that nearly all of Gemini's delay comes before its first word: 7 to
  18 seconds when Google was overloaded, and then the rest within about 2 seconds. So streaming alone saves
  little. If Gemini hasn't started after 6 seconds, Groq now takes over.

83 tests pass. The full evaluation has not been rerun since this change.

## Problems and fixes

| Problem | Fix |
|---|---|
| Windows Application Control blocked the Python created by `uv` | Used the installed Python 3.13 with its standard `venv` |
| It also blocked `grpc`, which `qdrant-client` needs | Removed `qdrant-client`; Qdrant will be called over HTTP |
| Two entries were missing from the Workload Management page, because section listings come in two formats | Cleaner now handles both, with a test for each |
| `--refresh` would have crashed on a "not modified" reply, which was mistaken for a redirect | Fixed; found by a unit test |
| Every database connection wasted about 2.3 seconds, because Windows tried `localhost` over IPv6 first | Use `127.0.0.1` |
| Plural handling turned `kubernetes.io/tls` into `kubernetes.io/tl` | Only plain words are shortened; found by a test |
| `gemini-3.8-flash` replied "high demand" or took 30 seconds | Use `gemini-3.5-flash-lite` first |
| An answer stopped mid-sentence, because a quote mark ended the model's JSON text early | The model is told to escape quotes, and cut-off answers go to the backup |
| When Gemini was over quota, the API waited before trying the backup | It now switches immediately if the wait would be long |

## Known limits

- Link addresses are dropped; only the link text is kept.
- Diagrams are kept only as their alt text.
- The Groq backup refuses a little less reliably than Gemini. For "How do I set up an Ingress with
  TLS?" it sometimes explains TLS Secrets and says the Ingress part is not covered.
- Embeddings only come from Gemini. If that service is down, questions fail with a clear error.
- Gemini's free tier allows 1,000 embeddings a day. A full index uses 232, and each new question 1.
  When they run out, questions fail with a "busy or over quota" error until the next day.
- The fact check covers numbers and code only. A wrong statement in plain words can still get through.
- Speed depends on how busy Gemini is. Some questions take over 10 seconds.
