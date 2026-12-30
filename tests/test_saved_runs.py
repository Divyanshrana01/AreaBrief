# Marks the saved answers of our newest systems again, with the code of today and without any AI. The same marks must
# come out. So no score we show can rest on old marking code, or on a result file that somebody changed.
import json
import shutil
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).parent.parent / "evals"
sys.path.insert(0, str(EVALS))

import run_adverts
import run_chat
import run_eval
import run_guards
import run_team

# How each script is started for a system or a set of questions, and how the names of its result files start.
SCRIPTS = [
    *((run_eval, ["--system", system, "--set", asked], f"{'v2_' if asked == 'v2' else ''}{system}")
      for system in ("baseline_b_5", "agent_v1_5") for asked in ("v1", "v2")),
    *((run_team, ["--system", system], f"team_{system}") for system in run_team.SYSTEMS),
    *((run_chat, ["--set", name], run_chat.SYSTEM + ("" if name == "main" else f"_{name}")) for name in run_chat.SETS),
    *((run_adverts, ["--set", name], run_adverts.SYSTEM + ("" if name == "first" else f"_{name}")) for name in run_adverts.SETS),
]
# Every finished run of these. A run that was stopped half way has no summary, and would need an AI to go on.
RUNS = [(script, [*asked, "--run", str(number)], path.name) for script, asked, name in SCRIPTS for number in range(1, 10)
        if (path := EVALS / "results" / f"{name}_{run_eval.MODEL}_run{number}.json").exists() and json.loads(path.read_text())["summary"]]


# The scripts write their marks into the files, so they get a copy.
@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("copy") / "evals"
    shutil.copytree(EVALS, folder, ignore=shutil.ignore_patterns("fixtures", "__pycache__"))
    return folder


def test_there_are_runs_of_every_script():
    assert {script for script, _, _ in RUNS} == {run_eval, run_team, run_chat, run_adverts}


@pytest.mark.parametrize(("script", "asked", "name"), RUNS, ids=[name.removesuffix(".json") for _, _, name in RUNS])
def test_same_marks_again(monkeypatch, copy, script, asked, name):
    monkeypatch.setenv("OPENAI_API_KEY", "none")  # with nothing left to answer, it is never used
    monkeypatch.setattr(script, "EVALS", copy)
    monkeypatch.setattr(sys, "argv", ["script", *asked])
    script.main()
    assert json.loads((copy / "results" / name).read_text()) == json.loads((EVALS / "results" / name).read_text())


# The comparison of our own checks with NeMo Guardrails also comes from the saved runs.
def test_same_comparison_again():
    saved = json.loads((EVALS / "results" / f"guards_compared_{run_guards.APP[-2:]}.json").read_text())
    assert json.loads(json.dumps(run_guards.show())) == saved
