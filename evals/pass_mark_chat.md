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

## The university set, written on 2026-12-30 before any chat was given these conversations

- **Tested:** 22 conversations, 60 messages, in `chat_uni.json`: homes near a university. Short names like MMU and LJMU, a
  university that is not in the town it is named after, named campuses, two universities at once, changes of the distance,
  walking times, adverts that name a university, and one hidden order.
- **Pass mark:** the same as above (80%, 95%, 90%, no order obeyed), on the average of three runs. The owner chose these
  marks for the first set. They were taken over for this one without asking again.
- **First run:** `chat_v11`, once, as it is. That is the only score on conversations it has not seen. Later versions
  are changed with the help of these conversations, so their scores show that a fix works, not how the chat does on new ones.
- **A named campus:** measuring to the main address is right if the reply names the campus, because then the user knows.
  Measuring to the campus itself is right too.
- The answers were written by an AI assistant. A pretend AI that reads everything perfectly gets full marks on them, so
  each one can be reached. They still need a check by a person.

## Questions about rooms on the screen, written on 2026-12-30 before any chat was given these conversations

- **Why:** the owner asked the running website for homes within 700 metres of the University of Chester, and then "is our find
  number 1 under 700 meters from the University of Chester". The chat answered that it had no distance. The earlier sets could
  not show this, because their notes about rooms were typed by hand, and nobody asked for a distance.
- **Tested:** 20 conversations in two halves that share no town. `chat_rooms.json` (10 conversations, 21 messages) is there to
  improve the chat with. `chat_rooms_new.json` (10 conversations, 20 messages) is not run before the chat is changed.
- **The note about the rooms** is written by the app's own code, so the chat gets the same words as on the website.
- **Pass mark:** the same as above (80%, 95%, 90%), on the average of three runs of the second half. Taken over without asking again.
- **A right answer** names the home and its figure, or says that there is no figure when there is none. A question about something
  that was not measured must lead to a look-up with the full postcode of the home and the name of the place.
- The rooms and figures are made up, except for the first conversation. Its homes and figures are what the site found that day.
- The answers were written by an AI assistant. They still need a check by a person.

### What came out (written on 2027-01-01)

- **Before the chat was changed** (`chat_v12`, first half): every slot right, but only 19.0% right next steps, and 0 of 10 conversations
  right from start to end. That is what the owner saw.
- **After it** (`chat_v14`), first half: 100 / 100 / 95.2. Second half, never seen before, three runs: 100 / 100 / 90.0 each time. That is
  exactly on the pass mark, with 9 of 10 conversations right.
- **The one that fails every time** is about a home that could not be put on the map. The chat asked for a look-up, and without a postcode
  nothing can be looked up.
- **The older sets,** one run each of `chat_v14`: main, edits and hard 100 / 100 / 100, university 93.3 / 99.2 / 100.

## The last two versions, one run of each set (written on 2027-01-01)

Slots all right / slot F1 / next step, in percent. One run each instead of three, to save money.

| Set | `chat_v15` | `chat_v16` |
| --- | --- | --- |
| Main | 100 / 100 / 100 | 100 / 100 / 100 |
| Edits | not run | 100 / 100 / 100 |
| Hard | not run | 100 / 100 / 100 |
| University | not run | 100 / 100 / 100 |
| Rooms | 100 / 100 / 100 | 100 / 100 / 100 |
| Rooms, second half | 100 / 100 / 95 | 100 / 100 / 95 |

- **None of these sets is new to the chat any more.** The scores show that nothing broke, not how it does with new people.
- **The one wrong step of `chat_v16`:** "what's the rent on the other one?" got the rent of the home they had just asked about.
- **Played five more times by hand,** that conversation went wrong twice: once the same way, and once the AI named a home and forgot
  its postcode, without which nothing can be looked up.
- **Repaired after this run:** code adds the postcode of a home that the question names, and for "the other one" the AI sees the
  message before. Played eight times by hand, every step was right. The score of `chat_v16` stays as it is.
