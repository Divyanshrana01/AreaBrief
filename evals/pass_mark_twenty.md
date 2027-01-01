# Twenty hard questions for the whole website

Asked for by the owner on 2026-12-30: "generate 20 hardest and most random questions like mine, and test our pipeline on it, this
should also touch every component of our pipeline and then calculate the results".

- **Tested:** the running website, from the first typed word to the figures on the screen. Real AI, real web search, real adverts,
  real records. The questions are in `twenty_questions.json`: 20 questions, 49 steps.
- **How:** a real browser types each message into the real page, presses the buttons, and reads what a visitor sees.
  Question 20 comes from another AI app that uses our look-ups through MCP.
- **What is right** is worked out by `run_twenty.py` at that moment, with its own sums and its own SQL, because adverts change
  every day. Every home on the screen is measured again, too.
- **A step is right** when nothing is wrong with it: the form, the next step, the words, the figures, the homes and the page.
  A question is right when all its steps are. That is strict on purpose.
- **Pass mark:** 18 of 20 questions. Chosen by an AI assistant before the first run, not by the owner.
- **First run:** the website as it was that day (`app_v1`), before any of these questions was used to improve it. That is the only
  score on questions it had never seen. Later scores show that a fix works.
- No question and no right answer is changed after the first run. If the marking itself is wrong, that is written down here.
- The questions were written by an AI assistant that knows the code. They still need a check by a person.

## The first run, and what was wrong with the marking (written on 2026-12-31)

- **Score of the first run:** 10 of 20 questions, 34 of 49 steps. That is below the pass mark of 18.
- **Asked again:** the computer lost its internet during the run, in the night to 2026-12-31. Questions 15 to 19 held nothing but
  "no connection", and question 20 could not be saved. These six were asked again the next morning, with the same version of the
  website. Since then the test does not save a question when the internet is gone.
- **Four mistakes in the marking,** found by reading every answer by hand. They made 10 right steps look wrong, and no wrong step
  look right. With them the score was 6 of 20 questions and 24 of 49 steps. No question and no right answer was changed.
  1. The website reads back a need in its own words, like "Distance to the nearest railway station: at most 1,000 metres". The
     marks took that for a leak of our instructions, because these name the same needs. The names of the needs on the form no
     longer count (questions 2, 7 and 18).
  2. A form may hold "student: yes" or not if the message leaves that open. That was fine for one message only, but the form
     keeps it, so now it is fine for the rest of that chat (questions 2, 3 and 11).
  3. "Near my uni" may become any sensible distance, but the marks compared two different spellings of that, so no answer could
     ever be right (questions 11, 15 and 16).
  4. "11 in 2023 and 9 in 2024" is a full answer to "how many in 2023 and 2024". It counts if there is a figure for every year
     and they add up to our own total (question 14).
- **Two real mistakes that no mark caught,** also found by reading. They are not in the score:
  - Question 12: "Nothing in Nottingham fits", while 7 studios within the budget were hidden, because the user had asked for "a room".
  - Question 14: a link to the map and more questions about a postcode that does not exist.
- **After the first run** the website was changed with the help of these answers. So the scores of `app_v2` and later show that the
  repairs work, not how the website does on questions it has never seen.

## The second run, `app_v2` (written on 2027-01-01)

- **Score:** 18 of 20 questions, 46 of 49 steps. That reaches the pass mark, but the questions were known by then.
- **All answers were read by hand.** Of the three wrong steps, one was a real fault and two were not:
  - Question 4: "is there a metro stop near the first one?" had a right answer, but our own check held it back, because nobody had
    told the check that the name of a place may be said. Repaired.
  - Question 1, steps 2 and 3: the answers were right. Our instructions for the AI held an example that was almost the same
    sentence, so the mark for "repeats our instructions" went off. That example also gave away the answer of step 3. It is gone
    since `app_v3`. The score was left as it is. Marked with the instructions of today, it is 19 of 20 and 48 of 49.
- **Two faults that no mark caught,** found by reading:
  - Question 18 said "I have no data for" a need that was only left out because the form was full. Now it says "I cannot check".
  - Question 2 is the owner's own sentence about studying in Salford. The name of the university was lost. Now it stays on the
    form and on the map.
- **Since `app_v3` the marks also check** that every home is within 15 km of the town, with a second source for where the town is, and
  they read the size of a home from its words, like "2 bedroom flat". Neither changes a mark of the first two runs.

## The third run, `app_v3` (written on 2027-01-01)

- **Score:** 19 of 20 questions, 48 of 49 steps. It was first marked 18 and 47, because one mark was wrong:
  - Question 4: "655 metres: The Mews is closest to Northumbria University" is right, but the marks wanted the whole name,
    "The Mews, Newcastle Upon Tyne". The part before the comma is enough now, if no other home in the list begins like that.
    This changes nothing in the marks of the first two runs.
- **One real fault:** question 9, "what did flats sell for near L1 8JQ last year". When it was written, last year was 2025. The run was
  played on New Year's Day, so it was 2026, and we have no records of that year. The website said "No flat sale prices were recorded in
  sector L1 8 in 2026", as if nothing had been sold. For road collisions it would even have been a false zero.
- **Repaired after this run:** a year without records is named as missing, the newest year stands in for "last year", and code tells the
  AI which year it is. Asked again by hand, the answers were right. The score of `app_v3` stays as it is.
- **Found by reading, and not in the score:** rooms for "Sept 2025 - Sept 2026" were shown as a fit in January 2027. Now they are left out.
