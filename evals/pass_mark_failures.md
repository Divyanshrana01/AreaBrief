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
