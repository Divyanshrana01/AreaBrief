# AreaBrief

**Ask a question about a postcode in Great Britain. Get an answer where every listed figure is traced back to a public record.**

![AreaBrief answering a question about CH1 2HU, with the figure checked against HM Land Registry and a map of local records](assets/answer.png)

## The problem

If you are moving house, the facts about an area are free but scattered. Sale prices are on one website, crime on
another, road collisions in a large spreadsheet.

You could ask a chatbot instead, but it can make up a number that looks real, and you have no way to tell.

## What AreaBrief does

You type a question in normal English, such as *"Compare 2024 house prices around LS1 4AP and M1 1AE"*. Then:

1. An AI model decides which records it needs.
2. Ordinary code looks those records up.
3. The AI writes a short answer from what was found.
4. The answer lists its key figures. Ordinary code checks that **every listed figure really appears in the records**.
   If one does not, the page marks it "Not verified".

It covers five things: sale prices, crime, road collisions, railway stations and grocery stores.

It gives facts, not verdicts. It is told to refuse questions like "is this area safe?", because a count of records
cannot answer them.

## A quick tour

**See the agent work.** Each look-up appears as it happens, and small characters walk round the map while it searches.

![A search in progress, with a list of steps on the left and small drawings walking round a circle on the map](assets/searching.png)

**Compare two places.** The map, quick facts and price chart come straight from the database, so they work without AI.

![Leeds and Manchester postcodes side by side on a green road sign](assets/compare.png)

You can also:

- click a figure to light up the records behind it on the map
- click the map key to show or hide collisions, stores and stations
- share a place with a link, like `/?postcode=CH1+2HU`
- open a saved answer without using the AI at all

## How it works

```mermaid
flowchart TD
    Q["You ask a question"] --> F["Code looks up the postcodes"]
    F --> A["AI chooses what to look up"]
    A -->|needs data| T["Code runs the look-ups"]
    T -->|results| A
    A -->|has enough| W["AI writes the answer"]
    W --> C["Code checks every listed figure"]
    C --> P["You see the answer and its sources"]
    T --- D[("Postgres: prices, collisions, stations, stores")]
    T --- L["Live: police.uk and postcodes.io"]
```

The loop between "AI chooses" and "Code runs" is what makes this an **agent**. It decides its own next step from what
it has found so far, and it is made to stop after 8 rounds.

The AI never touches the database. It can only ask for one of six fixed, read-only look-ups.

**How a figure is checked.** Every look-up gets a receipt number, and its result is saved. Each listed figure
must name its receipt. Plain code then opens that receipt and looks for the same figure. No AI marks its own work.

This proves that a listed figure came from the records. Code also checks that every number written in digits in the
summary has something behind it. It cannot tell if two correct figures were swapped between places, so the page also asks
readers to check important figures.

## Does it work?

One good demo proves little, so the project has a fixed test of **40 questions**. They include simple ones, typos,
sources switched off on purpose, and hidden instructions that try to trick the AI. The right answers were worked out
beforehand by separate code.

The agent has to beat two simpler systems. Each one answered all 40 questions three times:

| System | What it does | Right answers, average | Cost per question |
|---|---|---|---|
| AI alone | Answers with no data to look at | 12.3 of 40 | $0.0002 |
| Fixed script | Runs every look-up every time, then the AI writes | 37.7 of 40 | $0.0005 |
| **Agent** | Chooses its own look-ups | **39.7 of 40** | $0.0007 |

**The agent did not pass.** The pass mark was set before any agent scores were seen: at least 4 more right answers than
the fixed script, at no more than twice its cost. It got 2 more, at 1.5 times the cost.

About these numbers:

- The agent was improved after seeing which of these questions it got wrong. So its score shows that known faults are
  fixed, not how it does on new questions. A new set is planned.
- The fixed script now gets so many right that no agent could be 4 ahead. The test has become too easy to separate them.
- Every system uses OpenAI's `gpt-6-luna`, and costs use its published price.
- The agent scored 40, 39 and 40. The one miss was an honest "was not returned" for missing data, a phrase the marking
  code does not know. The mark was left as it is.
- Having code look up the postcodes first cut the typical wait from 7.8 to 6.4 seconds. The slowest answers did not
  clearly improve. Before that change the agent scored 40 in all three runs.
- The first version ran on another model and scored 34 of 40, the same as the fixed script did then.
- Every score comes from a file in [evals/results](evals/results). The app shows all 40 questions and answers on its
  "How this was tested" page.

![The testing page, showing 12.3 of 40 for AI alone, 37.7 for the fixed script and 39.7 for the agent](assets/tested.png)

## Built with

| Part | Tool | Why |
|---|---|---|
| Agent loop | LangGraph | Makes each step and stopping rule explicit |
| AI model | OpenAI `gpt-6-luna` | Cheap: about $0.0007 per question in our test |
| Web server | FastAPI | Checks inputs and can send steps live |
| Data | Postgres | Fast searches over 5.2 million sales and 514,000 collisions |
| Cache | Redis | Avoids asking public websites the same thing twice |
| Page | HTML, CSS and JavaScript | One page needs no framework or build step |
| Map | MapLibre and OpenFreeMap | Real streets with no key or fee |

## Run it yourself

You need [Docker](https://docs.docker.com/get-docker/), [uv](https://docs.astral.sh/uv/) and an
[OpenAI API key](https://platform.openai.com/api-keys) with some credit.

**1. Get the code**

```bash
git clone https://github.com/Divyanshrana01/AreaBrief.git
cd AreaBrief
cp .env.example .env
```

**2. Fill in `.env`**

```bash
OPENAI_API_KEY=your-key
POSTGRES_PASSWORD=areabrief
DATABASE_URL=postgresql://areabrief:areabrief@localhost:5433/areabrief
REDIS_URL=redis://localhost:6380
```

**3. Start the databases and load the data.** This downloads about 1 GB, once.

```bash
docker compose up -d
uv sync
uv run --env-file .env python scripts/load_price_paid.py
uv run --env-file .env python scripts/load_stats19.py
uv run --env-file .env python scripts/load_naptan.py
uv run --env-file .env python scripts/load_geolytix.py
```

**4. Start the app**, then open http://127.0.0.1:8000

```bash
uv run --env-file .env uvicorn areabrief.api:app
```

To run the tests, which never call the AI: `uv run --env-file .env pytest`

## Where things are

| Folder | What is inside |
|---|---|
| [src/areabrief/tools](src/areabrief/tools) | The six look-ups |
| [src/areabrief/graph](src/areabrief/graph) | The agent, and the two simpler systems it is compared with |
| [src/areabrief/citations.py](src/areabrief/citations.py) | The check on every listed figure |
| [src/areabrief/api.py](src/areabrief/api.py) | The web server |
| [src/areabrief/web](src/areabrief/web) | The pages |
| [evals](evals) | The 40 questions, right answers, scoring and results |
| [scripts](scripts) | Loads the public data |

## Known limits

- Northern Ireland is not covered. It uses a different map grid, which the look-ups cannot read yet.
- Distances are straight lines, not walking or driving routes.
- Sale prices cover England and Wales, for 2021 to 2025. They describe a postcode sector such as CH1 2, not one street.
- Crime data does not cover Scotland, and Greater Manchester Police does not publish its crimes in it.
- The free AI plan allows 100 requests a day, and one question uses about 3 to 5.
- It has no login or limit per visitor yet, so it is not ready to be put online for everyone.

## Data sources

- Contains HM Land Registry data and Department for Transport road safety (STATS19) and station (NaPTAN) data,
  Crown copyright and database right, under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- Crime data from [data.police.uk](https://data.police.uk/). Postcode locations from [postcodes.io](https://postcodes.io/).
- Contains GEOLYTIX Retail Points data, public sector information, Ordnance Survey, Royal Mail and National Statistics
  data, each with its own copyright and database right.
- Map from [OpenFreeMap](https://openfreemap.org/), OpenMapTiles and
  [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.
