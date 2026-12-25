"""CPU checks for the reported and optional Step 07 jobs."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
import jobs_spec
from export_eval_summaries import reported
from gpu_queue import load_jobs


def test_step07_paper_cohort():
    default = jobs_spec.jobs()
    with (ROOT / "data/results/eval_summaries.csv").open() as f:
        paper_e2 = {r["run"] for r in csv.DictReader(f) if r["run"].startswith("e2-tel")}
    assert {j["name"] for j in default if j["name"].startswith("e2-tel")} == {
        "e2-tel-s601-r3", "e2-tel-s603"}
    assert paper_e2 == {"e2-tel-r3-s601", "e2-tel-s603"}
    assert all(reported(run) for run in paper_e2)
    assert len(default) == 18
    optional = jobs_spec.jobs(extra_e2_602=True)
    assert [j["name"] for j in optional] == ["e2-tel-s602"]
    assert not reported("e2-tel-s602")


def test_separate_queue_files(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_spec, "BASE", tmp_path / "queue")
    monkeypatch.setattr(jobs_spec, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["jobs_spec.py"])
    jobs_spec.main()
    default = jobs_spec.BASE / "jobs.jsonl"
    original = default.read_bytes()
    monkeypatch.setattr(sys, "argv", ["jobs_spec.py", "--extra-e2-602"])
    jobs_spec.main()
    assert default.read_bytes() == original
    assert "e2-tel-s602" not in load_jobs(default)
    assert set(load_jobs(jobs_spec.BASE / "jobs_extra_e2_602.jsonl")) == {"e2-tel-s602"}


def test_optional_failure_cannot_block_paper_queue(tmp_path, monkeypatch):
    import argparse
    import json
    import gpu_queue

    monkeypatch.setattr(gpu_queue, "gpu_status", lambda: set())

    def finished_queue(name, definitions, failed=None):
        jobs = tmp_path / name
        jobs.write_text("".join(json.dumps(j) + "\n" for j in definitions))
        state = Path(str(jobs) + ".state.json")
        state.write_text(json.dumps({
            j["name"]: {"status": "fail(1)" if j["name"] == failed else "ok"}
            for j in definitions
        }))
        return gpu_queue.main(argparse.Namespace(
            jobs=str(jobs), state="", claim_dir="", done_dir="", exit_when_done=True,
            cwd=str(tmp_path), poll=0, host_label="cpu-test"
        ))

    assert finished_queue("jobs_extra_e2_602.jsonl", jobs_spec.jobs(True), "e2-tel-s602") == 1
    assert finished_queue("jobs.jsonl", jobs_spec.jobs()) == 0
    assert finished_queue("jobs.jsonl", jobs_spec.jobs(), "e2-tel-s603") == 1
