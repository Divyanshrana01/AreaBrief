# Pass mark for the second set of questions

Set on 2026-12-28, before any system answered these questions.

- **Compared:** the agent (`agent_v1_3`) and the fixed script with the same writer and figure check (`baseline_b_3`).
- **Runs:** three each, all 20 questions, on `gpt-6-luna`. Scores and costs are the average of the three runs.
- **To pass, the agent must:**
  - get at least **4 more** of the 20 questions right than the script, and
  - cost at most **2 times** as much per question.
- **Marks:** plain code marks every answer. Failed answers are read by hand, but no mark is changed after a run.

The questions were chosen to need flexible look-ups. The script's fixed look-ups cannot reach the answer to 8 of
the 20, so this set favours the agent on purpose.

The team of agents will get its own pass mark before its first run.
