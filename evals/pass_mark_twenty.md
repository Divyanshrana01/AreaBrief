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
