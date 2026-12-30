# AreaBrief

**Ask a question about a postcode in Great Britain. Get an answer where every listed figure is traced back to a public record.**

![AreaBrief answering a question about CH1 2HU, with both figures checked against public records and the matching stores shown on a 3D map of Chester](assets/answer.png)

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

**Start with the whole country.** Type a postcode and the map flies down to it. The buildings are real, and their
shadows are worked out from their heights.

![The opening page in night view, with England and its roads lit up on a round map](assets/england.png)

**See the agent work.** Each look-up appears as it happens, and small characters walk round the map while it searches.

![A search in progress, with a list of finished steps on the left and small drawings walking round the map](assets/searching.png)

**Compare two places.** The map, quick facts and price chart come straight from the database, so they work without AI.

![Leeds and Manchester postcodes side by side, with a price chart for each](assets/compare.png)

You can also:

- switch between day and night, where windows and street lamps light up
- click a figure to see the records behind it on the map
- click a fact under the map to show or hide those records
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
it has found so far, and it is made to stop after 8 rounds. One AI call may take 45 seconds, and no new one starts after about 90,
so a lost reply cannot leave you waiting for ever.

The AI never touches the database. It can only ask for one of six fixed, read-only look-ups.

**How a figure is checked.** Every look-up gets a receipt number, and its result is saved. Each listed figure
must name its receipt. Plain code then opens that receipt and looks for the same figure. No AI marks its own work.

This proves that a listed figure came from the records. Code also checks that every number written in digits in the
summary has something behind it. It cannot tell if two correct figures were swapped between places, so the page also asks
readers to check important figures.

## Find and compare homes

The "Find a home" page is one chat, for renting or buying. You say where you want to live, what you can pay and what you need nearby. Each
message can fetch results straight away, and they appear in the chat with a suggestion for what to do next:

- **Say a town**, and it finds websites with homes there. It uses [Tavily](https://tavily.com), a web search service.
  It leaves out Rightmove, Zoopla, OnTheMarket and OpenRent, whose terms do not allow automated tools. Only the town, the
  type of home, the number of bedrooms and the budget are sent, plus a search for student housing if you are a student.
- **Say you are a student**, and it also opens five student housing sites, copies out the rooms, keeps those that fit and
  shows them on a map. The AI only copies. Code checks that each rent and postcode is on the page, and that a building
  found by name has the right name. A place that is not sure is marked "approximate" or left off the map.
- **Name your university**, like "within 3 km of the University of Chester". Code measures the distance from each home to
  its main address, which gets a pin of its own.
- **Ask for a shop or a station nearby**, and the map also shows the nearest one, its name and how far it is.
- **Ask what rents are like**, and it gives the official average for the council area, next to the average of the student
  adverts it can read. For a postcode, it uses the adverts within 1 to 3 km of it.
- **Paste up to 6 homes**, and a small team of agents checks them against what you need.
- **Ask about a place**, like "what are the shops like near the second one?", and the agent looks it up.

If no room fits, you see the ones that come closest, and a button with the lowest rent on offer. If there are no rooms to
show, the map shows the town or postcode you asked for.

The AI turns each message into changes to a list of needs that the page keeps in the background. It gives back only the
changes, so a message about the station cannot alter the rent. If it is not clear which need you mean, it asks. Plain
code then decides what to fetch. The team that checks homes:

| Who | Job |
|---|---|
| Planner | Turns your messages into a list of needs. Code checks it, says what changed and asks for what is missing |
| Scouts | One for each listing, all at the same time. Each can only look up its own place |
| Challenger | Measures the deciding figures again, without being told what the scouts found |
| Writer | Explains the difference in words, using only checked figures |
| Plain code | Reads every figure, decides which listings fit, and throws out text it cannot prove |

The result also shows every listing on a map, with a pin in the colour of its verdict. A postcode covers a group of
homes, so the map colours every building within 50 metres of its point and does not claim to know the exact door.

Text in a listing is written by strangers and could hide instructions for an AI. So the scouts get only
a postcode and your list of needs, and the chat tells you every change it makes to that list.

The team has its own test, against one agent that does the whole job. It is the last one in the next part.

## Does it work?

One good demo proves little, so the project has fixed sets of questions. The right answers were worked out
beforehand by separate code. The agent has to beat simpler systems, and every system answers every question three times.

In the first two tests, the agent must get at least 4 more questions right than the fixed script, at no more than twice
its cost. That was set before any agent scores were seen.

**20 harder questions, on the first try.** They need several places at once, a wider circle, or a second look-up that
depends on the first.

| System | What it does | Right answers, average | Cost per question |
|---|---|---|---|
| Fixed script | Runs the same look-ups every time, then the AI writes | 9 of 20 | $0.0010 |
| **Agent** | Chooses its own look-ups | **17.7 of 20** | $0.0010 |

**The agent passed**, with 8.7 more right at about the same cost.

**The first 40 questions.** Simple ones, typos, sources switched off on purpose, and hidden instructions that try to
trick the AI.

| System | What it does | Right answers, average | Cost per question |
|---|---|---|---|
| AI alone | Answers with no data to look at | 12.3 of 40 | $0.0002 |
| Fixed script | Runs the same look-ups every time, then the AI writes | 36.3 of 40 | $0.0007 |
| **Agent** | Chooses its own look-ups | **40 of 40** | $0.0008 |

**The agent did not pass this one.** It got 3.7 more right and needed 4. The script is also good at everyday questions.

**The team against one agent.** 20 questions, each with up to six homes and up to six needs. An answer is right if its first
sentence names exactly the homes that fit, and it says which homes it could not check.

| System | Right answers, average | Cost per question | 95 of 100 answers are faster than |
|---|---|---|---|
| One agent | 18 of 20 | $0.0031 | 38 seconds |
| **Team** | **19 of 20** | $0.0026 | 17 seconds |

**The team passed, exactly on the line.** It had to give at most half as many wrong answers, and gave 1 against 2. Two of the
single agent's six wrong marks could be argued about, and the questions suit a team. So this is promising, not proof.

About these numbers:

- The harder questions suit the agent on purpose. The script's fixed look-ups cannot reach the answer to 8 of the 20.
- The first two sets have since been used to find and fix faults. The same 20 questions now give the agent 19 and the script 9,
  which shows that the fixes work, not how it does on new questions.
- The agent is slower. On the first 40 it typically takes 5.9 seconds, and the script takes 3.2.
- An earlier script without the figure check got 37.7 of the first 40 right, a little closer to the agent.
- The marking code is strict. It marks a few honest answers wrong because it does not know the phrase they use. Those
  marks were left as they are.
- Every system uses OpenAI's `gpt-6-luna`. Costs use its published price, before any discount for repeated text.
- Every score comes from a file in [evals/results](evals/results). The app shows every question and answer on its
  "How this was tested" page.

![The testing page, showing 9 of 20 for the fixed script and 17.7 for the agent on the harder questions](assets/tested.png)

## Built with

| Part | Tool | Why |
|---|---|---|
| Agent loop | LangGraph | Makes each step and stopping rule explicit |
| AI model | OpenAI `gpt-6-luna` | Cheap: about $0.0008 to $0.0011 per question in our tests |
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
# Optional, to find websites with homes in a town:
TAVILY_API_KEY=your-key
```

**3. Start the databases and load the data.** This downloads about 1 GB, once.

```bash
docker compose up -d
uv sync
uv run --env-file .env python scripts/load_price_paid.py
uv run --env-file .env python scripts/load_stats19.py
uv run --env-file .env python scripts/load_naptan.py
uv run --env-file .env python scripts/load_geolytix.py
uv run --env-file .env --with openpyxl python scripts/load_rents.py
```

**4. Start the app**, then open http://127.0.0.1:8000

```bash
uv run --env-file .env uvicorn areabrief.api:app
```

To run the tests, which never call the AI: `uv run --env-file .env pytest`

Some tests open the pages in a real browser. They need Google Chrome and the internet, and are skipped without them.

## Where things are

| Folder | What is inside |
|---|---|
| [src/areabrief/tools](src/areabrief/tools) | The six look-ups |
| [src/areabrief/graph](src/areabrief/graph) | The agent, and the two simpler systems it is compared with |
| [src/areabrief/citations.py](src/areabrief/citations.py) | The check on every listed figure |
| [src/areabrief/api.py](src/areabrief/api.py) | The web server |
| [src/areabrief/web](src/areabrief/web) | The pages, and the design system they share |
| [evals](evals) | The test questions, right answers, scoring and results |
| [scripts](scripts) | Loads the public data |

## Known limits

- Northern Ireland is not covered. It uses a different map grid, which the look-ups cannot read yet.
- Distances are straight lines, not walking or driving routes.
- Each university has one address here, its main one. If you name another campus, the chat measures to the main address and
  says so.
- Sale prices cover England and Wales, for 2021 to 2025. They describe a postcode sector such as CH1 2, not one street.
- Crime data does not cover Scotland, and Greater Manchester Police does not publish its crimes in it.
- It has no login or limit per visitor yet, so it is not ready to be put online for everyone.

## Data sources

- Contains HM Land Registry data and Department for Transport road safety (STATS19) and station (NaPTAN) data,
  Crown copyright and database right, under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- University addresses in England from [Get Information about Schools](https://get-information-schools.service.gov.uk/),
  Department for Education, under the same licence. In Wales and Scotland, from each university's own website.
- Crime data from [data.police.uk](https://data.police.uk/). Postcode locations from [postcodes.io](https://postcodes.io/).
- Contains GEOLYTIX Retail Points data, public sector information, Ordnance Survey, Royal Mail and National Statistics
  data, each with its own copyright and database right.
- Map from [OpenFreeMap](https://openfreemap.org/), OpenMapTiles and
  [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors. Places without a postcode are found with
  [Photon](https://photon.komoot.io/), a search over OpenStreetMap.
