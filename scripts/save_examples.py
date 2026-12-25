# Fills in the saved answers on the front page, by asking the real agent.
# Run: uv run --env-file .env python scripts/save_examples.py
# Only questions without an answer are asked, about 3 to 5 LLM requests each.
# To refresh one, delete everything but its "question" in examples.json. Read each answer before you commit it.
import datetime
import json

from areabrief.api import WEB, events

path = WEB / "examples.json"
examples = json.loads(path.read_text())

for example in examples:
    if "briefing" in example:
        continue
    # The last event is the answer, or an error such as a used-up daily limit.
    last = list(events(example["question"]))[-1]
    if last.pop("event") == "error":
        raise SystemExit(last["message"])
    example |= {"saved_on": datetime.datetime.now(datetime.UTC).date().isoformat(), **last}
    # Save after each one, so a later error loses nothing.
    path.write_text(json.dumps(examples, indent=1, ensure_ascii=False) + "\n")
    print(example["question"], "->", last["briefing"]["summary"])
