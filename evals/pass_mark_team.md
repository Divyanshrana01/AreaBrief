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
