# Failure recovery: what happens when a service breaks

The owner's list of metrics (2026-12-31) has "failure recovery" in it. Until now only 6 questions of the older tests had a broken
look-up. This test breaks every service that the website needs, one at a time, while a real browser uses the real website.

- **Tested:** 23 failures, in `failures.json`: the AI (7), the postcode service (3), the police service (2), the web search (2), the
  place search (1), our database (4), the store of saved copies (1), the letting agents' websites (2) and the whole internet (1).
- **How they break:** no connection, an answer that stops half way, "too many requests", an error of the service, or a web page
  instead of data. The failure happens inside the web clients, or in the line to the database. So the app runs its real code, and
  nothing in it knows that this is a test. Everything that is not broken is real.
- **A short failure** (8 cases) must not be felt at all. The answer gets the marks of a normal one.
- **In a long failure** (15 cases) the website must say what is missing, keep what still works, and invent nothing. A figure may be
  missing, but no figure may be wrong. An error must have a reason. A crash is always wrong. When the service is back, the same
  visitor goes on, and that answer gets the marks of a normal one.
- **A case is right** when nothing is wrong in any of its steps.
- **Pass mark:** 21 of 23 cases, and no invented figure at all. Chosen by an AI assistant before the first run, not by the owner.
- **First run:** the website as it was that day, before this test was used to improve it. Later runs show that the repairs work.
- No case and no right answer is changed after the first run. If the marking itself is wrong, that is written down here.
- The cases were written by an AI assistant that knows the code. They still need a check by a person.

## The first run (written on 2027-01-01)

- **Score: 19 of 23.** Below the pass mark of 21. No figure was invented (8 of 8).
- **One mistake in the marking,** found by reading every answer by hand. Before it was repaired the score was 18 of 23. Case 21 asks for at
  least 2 bedrooms. The page does not list a need that fits, because "2 bedroom flat" says it already, and the marks could not read
  that. No case and no right answer was changed.
- **Four real faults:**
  - Case 15, the worst one: without the place search the app did not know where Salford is, and then it let every home pass. It showed
    homes in Swansea, Leeds and Portsmouth as "fits". The marks first saw only that a hint was missing. Now they also check that a home is
    within 15 km of the town.
  - Case 16: after a restart of the database the first question failed. The app finds its dead connections one by one and waits
    longer after each one, so with four or more of them the time runs out.
  - Case 14: with the free web searches used up, the page said "I found no websites with homes". It could not search at all.
  - Case 22: one letting agent was down and its homes were missing, and nobody was told.
- **One weakness that no mark caught:** in case 23 the answer was honest, but it took 34.5 seconds, because every look-up waited 5 seconds
  for the same dead database.

## The second run, after the repairs (written on 2027-01-01)

- **Score: 23 of 23** (`failures_v2`). Short failures that nobody felt: 8 of 8, before 7. Long ones with an honest answer: 15 of 15, before
  12. No figure was invented (8 of 8). All 23 answers were read by hand as well, and the marks agree with what stands there.
- **Seconds to an answer while something is broken:** 6.0 in the middle and 18.0 at worst. Before it was 7.1 and 34.5.
- **What was repaired:**
  - Without the place search, the council of a postcode decides whether a home is in the town. The page also says that homes may be missing.
  - After a restart of the database, all its dead connections are replaced at once.
  - A database that does not answer gets a rest of 10 seconds. Until then every look-up fails at once and nobody waits for it again.
  - "I found no websites" is only said after a search that worked.
  - A letting agent that did not answer is named on the page.
- **What this does not show:** the set is known now. It shows that these repairs work, and nothing about failures that nobody thought of.
