# Pass mark for the advert reader

Agreed by the owner on 2026-12-29, before the test script gave any page to the reader.

- **Tested:** how well the AI copies homes from a web page (`adverts_v1`), after code has thrown away what is not on the page.
- **Pages:** 10 saved pages from the five student housing sites, in `advert_pages.json`. Every run reads the same text.
- **Runs:** three, on `gpt-6-luna`. Scores are the average of the three runs.
- **Right answers:** in `advert_answers.csv`, 30 rooms. Written before the first run by an AI assistant that read the pages by the
  rules below. It is another model than the reader, but it also wrote the reader's rules, so both may misread a page in the same way.
  The owner has not checked the answers.

| Score | What it means | Needs |
|---|---|---|
| Rooms found | Of the rooms on the pages, how many it copied with the right building and rent | 90% |
| Rooms true | Of the rooms it copied, how many are really on offer at that rent | 95% |
| Details right | Of the rooms found, how many have the right type and bedrooms | 90% |
| Rooms on pages without rents | Homes made up from vouchers or fees, over all three runs | 0 |

"Rooms true" needs more than "rooms found", because a wrong rent misleads the user and a missed room does not.

## How to write the right answers

Read `data/advert_pages/1.txt` to `10.txt`. For each room or home with its own rent, add one line to `advert_answers.csv`.

- **page:** the number of the file. If a page has no homes to rent, write one line with `none` as the building: `6,none,,,,,`
- **building:** its name, or house number and street, without the flat number. If a brand has no other name, brand and town, like `true Leeds`.
- **what:** the room type in a few words. No commas, or put it in quotes.
- **kind:** `room`, `studio`, `flat` or `house`. If two are fair, write both: `studio | flat`. For a shared house, write `house | room`.
- **rent** and **per:** the number, and `week` or `month`. If the page gives both, use either one. "From" prices count.
- **bedrooms:** 0 for a studio, 1 for a room. Leave it empty if the page does not say.
- Leave out what is sold out or let. If the same home is on the page twice, write it once.
- Two beds or two room types with different rents are two lines.

The line for `example` shows the format, for `data/advert_pages/example.txt`. It is not scored.

Then check the sheet, with no AI: `uv run --env-file .env python evals/run_adverts.py --check`

## Limits known before the first run

- 10 pages is a small set, so one mistake moves a score a lot. 15 of the 30 rooms are on one page.
- The two Hoots pages are about Chester, where the reader was tried while it was built. The other eight were not read by it in our trials,
  but the reader's rules were written by someone who had seen other pages of the same sites.
- Not tested: finding the pages, the postcode of a building, and whether a room is still free today.
- Each run also gives the scores without the two Hoots pages, as `not_seen_before`. The pass mark is for all 10 pages.
- No right answer is changed after the first run.

## The second set of pages (written 2026-12-30, before any run on it)

Real searches showed two things the first set could not: three new sites with other layouts, and long pages where the AI skips rows.

- **Pages:** 13, in `advert_pages_new.json`. Nine were drawn at random (seed 2028), three from each new site, out of the pages that searches
  in 25 towns had opened. The last four are the pages with the most amounts in pounds, one from each of four sites.
- **Changed before any run:** page 3 of the draw was the front page of a site, with a post about a room in a building without a name. It had two
  fair answers, so the next page of the same draw took its place.
- **Right answers:** in `advert_answers_new.csv`, 26 homes, written by an AI assistant by the same rules. The owner has not checked them.
- **Pass mark:** the same as above, taken over without asking the owner again.
- **Order:** the old reader runs first (`adverts_v3`), then the one that is told once which rents it skipped (`adverts_v4`).
  The new one also reads the first set again, to see that nothing got worse.
- Page 13 was looked at while the new check was planned. `not_seen_before` leaves it out.

### What happened (added after the runs, the pages, answers and marks above did not change)

- `adverts_v4` failed on this set. It was told about every amount on the page that was not in its list, and then it added homes that the page
  does not have, like five more room types at the lowest rent. It does not go into the app.
- `adverts_v5` hears only about rents in **tables**, the place where rows were really skipped, and keeps the old rules word for word.
- From then on this set is not an unseen test any more. The first unseen score is the one of `adverts_v3`.
- `adverts_v6` names the rents of the tables in its first question, so no second question is needed. A page with a long table took 21 to 25
  seconds with two questions and 10 to 16 with one.
- Tried and left out: less thinking. With `reasoning_effort` "none" or "low" a page is read 2 to 3 times faster, but one pass over both sets
  gave rents to rooms that do not have them (five on page 7 each time) and missed others (none: two homes, low: one).
- `adverts_v6` missed the pass mark on this set: 94.6% of its rooms were true, and 95% are needed. In one of three runs it gave the lowest rent
  of a building to all six room types. That page has no table, so this can happen in every version. In `adverts_v7` code counts how often a
  rent stands on the page. More rooms than that become one entry, "Cheapest room". Tried on the saved answers of 146 real pages first:
  it changed one page, and that one was wrong before.
