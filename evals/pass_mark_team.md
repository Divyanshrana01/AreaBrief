# Pass mark for the team of agents

Set on 2026-12-29, before any system answered these questions.

- **Compared:** the team (`team_v1`), the single agent (`agent_v1_5`) and the fixed script (`baseline_b_5`).
- **Same start for all:** the same homes and the same needs. The team gets them as data, as in the app. The other two get
  them as a text that code writes from the same data.
- **Runs:** three each, all 20 questions, on `gpt-6-luna`. Scores, costs and times are the average of the three runs.
- **To pass, the team must:**
  - give at most **half as many wrong answers** as the single agent (if the single agent has none, the team must have none),
  - cost at most **2 times** as much per question, and
  - have a 95th percentile answer time of at most **1.5 times** the single agent's.
- **A right answer:** the first sentence names exactly the homes that fit, and every home that we cannot be sure about is
  named with words that say something is missing. Plain code marks this, in the same way for all three.
- **Also reported, not in the pass mark:** the share of figures shown right, the cost of each agent, and how often the
  second check (the challenger) changed something.
- **After a run:** failed answers are read by hand. No right answer and no mark is changed.

What to know when reading the result:

- The questions were written by the builder of the team, to be harder than the earlier sets: up to six homes and six needs,
  homes exactly on a limit, missing data, a broken look-up and hidden orders. That favours a team on purpose.
- Code writes the first sentence of the team's answer. An AI writes it for the other two. So this measures the whole
  design, not only the number of agents.
- The figures the reader sees are counted from the table of the team, and from the list of findings of the other two.
- Three faults in the marker were found and fixed with made-up sentences, before any scored run.

## team_v2, written on 2026-12-30 before its first run

- **What changed:** plain code now measures every need whose words it knows, which are all the wordings the chat uses. An AI
  scout is only asked for a need in other words, and the challenger only checks figures that came from an AI.
- **Why:** in `team_v1` a scout said "No records were found" without having asked for that type of home (question `set_02`,
  in all three runs). All 1,076 needs in the saved chat runs use one of seven fixed wordings, so no AI is needed to read them.
- **Same questions, same right answers, same pass mark.** The single agent is not run again: its three runs from
  2026-12-29 are used, because nothing in it has changed.
- **What to know when reading the result:** every need in these questions uses a fixed wording. So this test no longer says
  anything about the AI scouts and the challenger. Their last scores are those of `team_v1`.

## team_v3, written on 2026-12-30 before its first run

- **What changed:** the team can also measure the distance to the nearest bus stop and to the nearest tram or underground
  stop. Nothing changed in how it handles the other needs.
- **Same questions, same right answers, same pass mark.** No question asks for a bus or a tram stop. So this run only shows
  that nothing else broke. The new look-ups have their own tests, and were compared with the government's file by hand.
