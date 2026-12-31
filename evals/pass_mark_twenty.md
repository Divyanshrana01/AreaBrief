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
