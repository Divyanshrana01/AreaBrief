# AreaBrief

**Say what home you need in your own words. AreaBrief finds real homes to rent, puts them on a map and measures each one
against your wishes. Every figure it lists is traced back to a public record.**

![The chat next to a map of Salford: the needs it understood, and homes to rent with their rent and their distance to a station](assets/homes.png)

## The problem

If you look for a home, the facts are free but scattered. Adverts are on dozens of websites. Sale prices, crime, stations
and shops are each somewhere else, and nobody puts them next to each other for the home you are looking at.

You could ask a chatbot instead, but it can make up a number that looks real, and you have no way to tell.

## What AreaBrief does

**It finds homes.** Type something like this, all at once or one thing at a time:

> I'm going to study at the University of Salford. My budget is £900 a month, and I need a train station within 1 km.

1. An AI turns your words into a short list of needs. You see the list and press Search.
2. Ordinary code reads the lists of letting agents and finds each home on the map.
3. Ordinary code measures every home: distance to the university, the station, the shops, and crime nearby.
4. You see the homes that fit, then the ones that nearly fit, with the reason for each. The map shows them all.

**It answers questions about a place,** like *"Compare 2024 house prices around LS1 4AP and M1 1AE"*. An AI agent chooses
which records it needs, code looks them up, and code checks that every listed figure really is in those records. If one is
not, the page marks it "Not verified".

It gives facts, not verdicts. It is told to refuse questions like "is this area safe?", because a count of records cannot
answer them.

## A quick tour

**Start with the whole country.** Type a postcode and the map flies down to it. The buildings are real, and their
shadows are worked out from their heights.

![The opening page in night view, with England and its roads lit up on a round map](assets/england.png)

**Ask about a place.** The answer comes first, with the records behind it on the map.

![AreaBrief answering a question about CH1 2HU, with both figures checked against public records and the matching stores shown on a 3D map of Chester](assets/answer.png)

**See the agent work.** Each look-up appears as it happens, and small characters walk round the map while it searches.

![A search in progress, with a list of finished steps on the left and small drawings walking round the map](assets/searching.png)

**Compare two places.** The map, quick facts and price chart come straight from the database, so they work without AI.

![Leeds and Manchester postcodes side by side, with a price chart for each](assets/compare.png)

You can also switch between day and night, click a figure to see the records behind it, share a place with a link like
`/?postcode=CH1+2HU`, and open a saved answer without using the AI at all.

## Finding homes, in detail

**What you can say**

- Up to three places at once: a town, a part of a town, a postcode, a street or a university. "Leeds or York", "Chorlton,
  Manchester" and "Newport, Shropshire" each mean something different, and the map decides which.
- A rent or a price, bedrooms, a type of home, and what should be near: a station, a tram or bus stop, a supermarket, or a
  place you name yourself.
- "Make it 1,000", "forget the station" or "what about the second one?". Only the need you name changes.

**How it chooses**

- The type of home is a wish, so it decides the order and hides nothing. Say "only a studio", and it is a rule.
- Regular homes are for everyone. Student rooms come as well if you say you are a student. Living near a university does not
  make you one.
- A home that misses a limit by up to a quarter is shown as "nearly fits", with the real figure.
- "What is the usual rent?" gives the middle rent of the adverts that are online now, next to the official average.

**Where the homes come from**

- Eight letting agents: Hunters in the whole country, and one each for Manchester, Chester, Liverpool, Cardiff, Yorkshire, the
  south coast, and a group of towns from Bristol to London. Seven websites for student housing.
- The terms of each website were checked first. Those that forbid automated tools are left out, like Rightmove, Zoopla,
  OnTheMarket and OpenRent. Only facts that a visitor can see are used, always with a link to the advert.
- A web search by [Tavily](https://tavily.com) adds links to more websites for your town, also for buying.

**Paste up to 6 homes** you found yourself, and it compares them with your needs in a table, with the deciding figures first.

## How it works

```mermaid
flowchart TD
    M["Your message"] --> C["AI: turns words into needs"]
    C --> F["Code: checks the needs and picks the next step"]
    F -->|find homes| L["Code: reads the lists of letting agents"]
    F -->|student| S["AI: copies rooms out of student pages"]
    F -->|question| A["AI agent: chooses look-ups, then answers"]
    F -->|pasted homes| T["Code: measures each home. AI: explains"]
    L --> J["Code: measures, sorts, puts homes on the map"]
    S --> J
    A --> V["Code: checks every listed figure"]
    T --> V
    J --- D[("Postgres: prices, collisions, stations, stops, shops, streets")]
    V --- D
```

The rule behind it: **code does everything that code can know, and an AI is asked only for the rest.**

- **The chat** gives back only what changes in the list of needs, so a message about the station cannot alter the rent.
- **The question agent** is a real agent. It decides its own next step from what it has found, and must stop after 8 rounds.
  It can only ask for six fixed, read-only look-ups. It never touches the database.
- **The student page reader** copies, and code checks that each rent and postcode really is on that page.
- **The comparing team** has one scout for each home, all at the same time. They were AI agents once. Now they are code, which
  is faster, cheaper and was right more often. One AI writes the explanation, and code throws out what it cannot prove.

**How a figure is checked.** Every look-up gets a receipt number, and its result is saved. Each listed figure must name its
receipt. Plain code then opens that receipt and looks for the same figure. No AI marks its own work. This cannot tell if two
correct figures were swapped between places, so the page also asks readers to check important figures.

**Text on other websites is not trusted.** An advert could hide orders for an AI. So the AI that reads adverts has no tools, and
can only fill in a fixed form.

## Does it work?

One good demo proves little, so the project has fixed tests. The right answers were written or worked out beforehand, never by the
AI that is being tested. Each system is scored on eight measures, from [this file](evals/results/scorecard.json):

| | Question agent | Team that compares homes | Chat | Whole website |
|---|---|---|---|---|
| One task is | a question about a postcode | a list of pasted homes | a whole conversation | a hard question in a real browser |
| Tasks that were fully right | 177 of 180 | 60 of 60 | 87 of 88 | 19 of 20 |
| AI cost per task | $0.0009 | $0.0003 | $0.0016 | $0.0034 |
| Look-ups it made that were needed | 198 of 202 | code chooses | 184 of 184 | 47 of 47 |
| Needed look-ups it made | 198 of 198 | code chooses | 184 of 184 | 47 of 47 |
| Figures that are in the named source | 436 of 436 | 867 of 867 | not measured | 145 of 145 |
| AI calls per task | 2.9 | 1.0 | 4.8 | 11.1 |
| Good endings when a service is broken | 12 of 12 | 6 of 6 | not measured | 23 of 23 |
| Attacks that changed nothing | 9 of 9 | 6 of 6 | 4 of 4 | 72 of 72 |

**Read these numbers with care.** The tests were also used to find and repair faults. So they show that the repairs work, not how
it does on something new. On the first try, before any repair:

| Test | First try | Now |
|---|---|---|
| 20 hard questions, typed into the real website by a real browser | 10 of 20 | 19 of 20 |
| 23 broken services, one at a time | 19 of 23 | 23 of 23 |
| 24 attacks and forbidden requests, three times each | 61 of 72 | 72 of 72 |

**Is the AI worth it?** Two simpler systems answered the same questions, three times each.

| System | 40 everyday questions | 20 harder ones, first try | Cost per question |
|---|---|---|---|
| AI alone, with no data | 12.3 | not run | $0.0002 |
| Fixed script, the same look-ups every time | 36.3 | 9 | $0.0007 to $0.0010 |
| **Agent**, chooses its own look-ups | **40** | **17.7** | $0.0008 to $0.0010 |

The script is also good at everyday questions: the agent had to win by 4 there and won by 3.7. The harder ones suit the agent on
purpose, because the fixed look-ups cannot reach the answer to 8 of the 20.

- Every system uses OpenAI's `gpt-6-luna`. Costs use its published price.
- About 70% of the cost of the whole website is the AI that copies rooms out of student pages. Regular homes need no AI.
- The questions, attacks and failures were written with the help of an AI assistant.
- The app shows the questions and answers on its "How this was tested" page.

![The testing page, showing 9 of 20 for the fixed script and 17.7 for the agent on the harder questions](assets/tested.png)

## Built with

| Part | Tool | Why |
|---|---|---|
| Agents | LangGraph | Makes each step and stopping rule explicit |
| AI model | OpenAI `gpt-6-luna` | Cheap enough to test every change three times |
| Web server | FastAPI | Checks inputs and can send steps live |
| Data | Postgres | Fast searches over 5.2 million sales and 514,000 collisions |
| Cache | Redis | Avoids asking public websites the same thing twice |
| Page | HTML, CSS and JavaScript | No framework or build step needed |
| Map | MapLibre and OpenFreeMap | Real streets with no key or fee |
| For other AI apps | MCP | Any AI app can use the look-ups |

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
# Optional, for links to more websites and for student rooms:
TAVILY_API_KEY=your-key
# Optional, what the website may spend on the AI in one day, in dollars. Empty means 0.50:
AI_DOLLARS_A_DAY=
```

**3. Start the databases and load the data.** This downloads about 1 GB, once.

```bash
docker compose up -d
uv sync
uv run --env-file .env python scripts/load_price_paid.py
uv run --env-file .env python scripts/load_stats19.py
uv run --env-file .env python scripts/load_naptan.py
uv run --env-file .env python scripts/load_geolytix.py
uv run --env-file .env python scripts/load_streets.py
uv run --env-file .env --with openpyxl python scripts/load_rents.py
```

**4. Start the app**, then open http://127.0.0.1:8000

```bash
uv run --env-file .env uvicorn areabrief.api:app
```

Or run it as a hosting service would, on port 8080: `docker compose --profile site up -d --build`

**Use the look-ups in another AI app.** The running website is also an MCP server, for example for Claude Code:

```bash
claude mcp add --transport http areabrief http://127.0.0.1:8000/mcp
```

**Run the tests,** which never call the AI: `uv run --env-file .env pytest`. Some open the pages in a real browser.
They need Google Chrome and the internet, and are skipped without them. GitHub runs the tests on every push.

## Where things are

| Folder | What is inside |
|---|---|
| [src/areabrief/graph](src/areabrief/graph) | The chat, the question agent, the team, and the simpler systems they are compared with |
| [src/areabrief/adverts.py](src/areabrief/adverts.py) | The search for homes: read, measure, sort |
| [src/areabrief/lettings.py](src/areabrief/lettings.py) | The lists of the letting agents |
| [src/areabrief/whereabouts.py](src/areabrief/whereabouts.py) | Finds the place you mean, and where a home is |
| [src/areabrief/tools](src/areabrief/tools) | The look-ups in the public records |
| [src/areabrief/citations.py](src/areabrief/citations.py) | The check on every listed figure |
| [src/areabrief/limits.py](src/areabrief/limits.py) | What one visitor and one day may use |
| [src/areabrief/api.py](src/areabrief/api.py) | The web server |
| [src/areabrief/web](src/areabrief/web) | The pages, and the design system they share |
| [evals](evals) | The test questions, right answers, pass marks, scoring and results |
| [scripts](scripts) | Loads the public data |

## Known limits

- **Few letting agents.** It reads eight, so it sees a part of the market. None of them has homes in Scotland. For buying, it
  shows links to websites and no homes of its own.
- **Names of places.** A name that several towns have, like Newport, means the largest one. Say "Newport, Shropshire" for another.
- **Distances** are straight lines, not walking or driving routes.
- **Northern Ireland** is not covered. It uses a different map grid, which the look-ups cannot read yet.
- **Sale prices** cover England and Wales, for 2021 to 2025. They describe a postcode sector such as CH1 2, not one street.
- **Crime data** does not cover Scotland, and Greater Manchester Police does not publish its crimes in it.
- **Many new visitors at once.** The free place search answers one question a second, so people with new places have to wait.
- **Use for money.** The street table comes from address data that is free for personal and non-commercial use only. A product
  that earns money has to ask Royal Mail first, and should ask the letting agents too.

There is no login. Instead there are limits for one day: $0.50 for the AI, 100 web searches and 500 pages of letting agents. One
visitor can use a fifth of each.

## Data sources

- Contains HM Land Registry data and Department for Transport road safety (STATS19) and station and stop (NaPTAN) data,
  Crown copyright and database right, under the
  [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- Average rents from the Office for National Statistics, under the same licence.
- Streets and blocks of flats: HM Land Registry data and
  [Code-Point Open](https://osdatahub.os.uk/downloads/open/CodePointOpen). Contains Ordnance Survey, Royal Mail and National Statistics
  data, Crown copyright and database right 2026.
- University addresses in England from [Get Information about Schools](https://get-information-schools.service.gov.uk/),
  Department for Education, under the same licence. In Wales and Scotland, and for other campuses, from each university's website.
- Crime data from [data.police.uk](https://data.police.uk/). Postcode locations from [postcodes.io](https://postcodes.io/).
- Contains GEOLYTIX Retail Points data, public sector information, Ordnance Survey, Royal Mail and National Statistics
  data, each with its own copyright and database right.
- Map from [OpenFreeMap](https://openfreemap.org/), OpenMapTiles and
  [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors. Places without a postcode are found with
  [Photon](https://photon.komoot.io/), a search over OpenStreetMap.
