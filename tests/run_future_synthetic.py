"""Run only small synthetic contracts, with a process-wide data and network tripwire."""
import json
import os
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
BLOCKED=[ROOT/s for s in ("inputs","runs","logs","prior","recovery","release/G8_HumanSim/evidence")]
BLOCKED.append(Path("/mnt"))
counts={"blocked_opens":0,"network_attempts":0}


def guard(event,args):
    if event in ("socket.connect","socket.getaddrinfo","subprocess.Popen","os.system"):
        counts["network_attempts"]+=1
        raise AssertionError("external calls and subprocesses disabled in synthetic suite")
    if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
        path=Path(os.fsdecode(args[0])).resolve()
        if any(path.is_relative_to(parent) for parent in BLOCKED):
            counts["blocked_opens"]+=1
            raise AssertionError("protected input path in synthetic suite")


def run():
    sys.addaudithook(guard)
    tests=unittest.defaultTestLoader
    cases=tests.loadTestsFromName("test_future")
    cases.addTests(tests.loadTestsFromName("test_fieldwork_contracts"))
    cases.addTests(tests.loadTestsFromName("test_contact_policy"))
    cases.addTests(tests.loadTestsFromName("test_survey_frame"))
    for test in ("IssueContractTests.test_person_fold_and_issue_day_cutoffs",
                 "IssueContractTests.test_score_flow_is_exhaustive_and_keeps_empty_period",
                 "IssueContractTests.test_failed_and_constant_balancing_are_distinct",
                 "InputContractTests.test_changed_period_with_identical_arrays_is_rejected"):
        cases.addTests(tests.loadTestsFromName("test_panel_contract."+test))
    result=unittest.TextTestRunner(verbosity=2).run(cases)
    print(json.dumps(dict(scope="synthetic",tests=result.testsRun,skips=len(result.skipped),**counts)))
    return result.wasSuccessful() and not any(counts.values()) and not result.skipped


if __name__=="__main__":
    sys.exit(0 if run() else 1)
