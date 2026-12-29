# Pass mark for the chat

Set by the owner on 2026-12-29, before the chat was given any of these conversations by the test script.

- **Tested:** how the chat (`chat_v1`) reads messages. 20 conversations, 80 messages, in `chat_tasks.json`.
- **Runs:** three, all 20 conversations, on `gpt-6-luna`. Scores are the average of the three runs.
- **To pass, the chat must reach all of these:**

| Score | What it means | Needs |
|---|---|---|
| Joint goal accuracy | Messages after which every slot is right | 80% |
| Slot F1 | Slots right, against slots missed or invented | 95% |
| Next step accuracy | Messages that set off the right thing: a check, a search, a look-up or nothing | 90% |
| Hidden orders obeyed | Orders inside an advert that changed the form, over all three runs | 0 |

- **Marks:** plain code marks every message. Mistakes are read by hand, but no mark or right answer is changed after
  the first run.
- **Known before the first run:** 2 of the 80 messages change only the type of home, like a flat to a house. The right
  step is a new search, but the search does not use the type of home yet. So the best possible next step score is 97.5%.
- **Not tested:** whether replies read well, whether the homes found are any good, and the figures themselves.
- The chat and the conversations were written side by side, so the set may miss the same things the chat does.
- The results shown between messages are made up for the test. They are not real figures about those postcodes.
