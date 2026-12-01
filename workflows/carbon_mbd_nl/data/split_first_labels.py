"""Splits a finished 'aims new' stage into seed.xyz (the frames it labelled) and relabel.xyz (the
structures it did not), so a resubmission labels only the second. Runs on the runner host:

    python data/split_first_labels.py
"""

from pathlib import Path

from ase.io import read, write
from jobflow_remote import get_jobstore
from jobflow_remote.jobs.jobcontroller import JobController

from autoplex_soap_turbo.payload import frames_from_payload

PROJECT = "autoplex"
FLOW = "carbon_mbd_nl"
DATA = Path(__file__).resolve().parent
STRUCTURES = DATA / "new_structures.xyz"
SEED = DATA / "seed.xyz"
RELABEL = DATA / "relabel.xyz"


def collect_output(jc: JobController, store) -> dict:
    """Output of the harvest job whose parents are this flow's 'aims new' calculations."""
    first = jc.jobs.find_one({"job.name": f"{FLOW} aims new 0"}, {"uuid": 1}, sort=[("created_on", -1)])
    if first is None:
        raise SystemExit(f"no job named '{FLOW} aims new 0'")
    collect = jc.jobs.find_one({"job.name": "collect_aims_mbd_nl", "parents": first["uuid"]},
                               {"uuid": 1, "state": 1})
    if collect is None or collect["state"] != "COMPLETED":
        raise SystemExit(f"the harvest of {FLOW} 'aims new' has not completed")
    return store.query_one({"uuid": collect["uuid"]}, properties=["output"], load=True)["output"]


def failed_indices(output: dict) -> list[int]:
    return [int(message.split(":", 1)[0].split()[1]) for message in output["failures"]]


def main():
    jc = JobController.from_project_name(PROJECT)
    store = get_jobstore(project_name=PROJECT)
    store.connect()
    output = collect_output(jc, store)
    structures = read(STRUCTURES, ":")
    labelled = frames_from_payload(output["frames"])
    failed = failed_indices(output)
    if len(structures) != output["n_structures"] or len(labelled) + len(failed) != len(structures):
        raise SystemExit(f"{len(structures)} structures, {len(labelled)} labelled, {len(failed)} failed")
    write(SEED, labelled, format="extxyz")
    write(RELABEL, [structures[i] for i in failed], format="extxyz")
    print(f"{SEED}: {len(labelled)} frames")
    print(f"{RELABEL}: structures {failed}")
    for message in output["failures"]:
        print("  ", message)


if __name__ == "__main__":
    main()
