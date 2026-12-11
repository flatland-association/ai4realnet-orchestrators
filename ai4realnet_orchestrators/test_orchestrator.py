import uuid

import mockito
import pytest
from mockito import mock, when, verify, verifyZeroInteractions

from ai4realnet_orchestrators.orchestrator import Orchestrator, TaskExecutionError
from ai4realnet_orchestrators.test_runner import TestRunner
from fab_clientlib import DefaultApi, ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest, ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner


def test_orchestrator():
    a = str(uuid.uuid4())
    f = str(uuid.uuid4())
    test_runner_dummy: TestRunner = mock()
    test_runner_yummy: TestRunner = mock()
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"dummy": test_runner_dummy, "yummy": test_runner_yummy, })

    when(test_runner_dummy).run().thenReturn([(a, "primary", 55), (a, "secondary", 88)])
    when(test_runner_yummy).run().thenReturn([(f, "primary", 99), (f, "secondary", 101)])
    orchestrator.run("subi", "fancy", ["dummy", "yummy"], fab=fab)
    verify(test_runner_dummy, times=1).init(submission_data_url='fancy', submission_id='subi')
    verify(test_runner_yummy, times=1).init(submission_data_url='fancy', submission_id='subi')
    verify(fab, times=1).results_submissions_submission_id_tests_test_ids_post(
        submission_id="subi",
        test_ids=["dummy"],
        results_submissions_submission_id_tests_test_ids_post_request=ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest(
            data=[
                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                    scenario_id=a,
                    scores={"primary": 55},
                ),
                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                    scenario_id=a,
                    scores={"secondary": 88},
                )
            ]
        )
    )
    verify(fab, times=1).results_submissions_submission_id_tests_test_ids_post(
        submission_id="subi",
        test_ids=["yummy"],
        results_submissions_submission_id_tests_test_ids_post_request=ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest(
            data=[
                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                    scenario_id=f,
                    scores={"primary": 99},
                ),
                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                    scenario_id=f,
                    scores={"secondary": 101},
                )
            ]
        )
    )
    mockito.unstub()


def test_orchestrator_undefined_test():
    orchestrator = Orchestrator(test_runners={"it": TestRunner("it")})
    with pytest.raises(TaskExecutionError) as exc_info:
        orchestrator.run("subi", "fancy", ["else"])
    assert exc_info.value.status == {"orchestrator": "FAILED"}
    assert exc_info.value.message.startswith("Test else not implemented in <ai4realnet_orchestrators.orchestrator.Orchestrator")


class RecordingTestRunner(TestRunner):
    def __init__(self, test_id: str, scenario_ids):
        super().__init__(test_id=test_id, scenario_ids=scenario_ids)
        self.ran = []

    def run_scenario(self, scenario_id: str, submission_id: str):
        self.ran.append(scenario_id)
        return {"primary": 1}


def test_orchestrator_restricted_scenarios():
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    restricted = RecordingTestRunner("restricted", [a, b])
    full = RecordingTestRunner("full", [a, b])
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"restricted": restricted, "full": full})
    orchestrator.run("subi", "fancy", ["restricted", "full"], fab=fab, scenario_ids={"restricted": [b]})
    assert restricted.ran == [b]
    assert full.ran == [a, b]
    assert restricted.scenario_ids == [a, b]
    verify(fab, times=1).results_submissions_submission_id_tests_test_ids_post(
        submission_id="subi",
        test_ids=["restricted"],
        results_submissions_submission_id_tests_test_ids_post_request=ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest(
            data=[ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(scenario_id=b, scores={"primary": 1})]
        )
    )
    mockito.unstub()


def test_orchestrator_unknown_scenario():
    a = str(uuid.uuid4())
    runner = RecordingTestRunner("it", [a])
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"it": runner})
    with pytest.raises(TaskExecutionError) as exc_info:
        orchestrator.run("subi", "fancy", ["it"], fab=fab, scenario_ids={"it": ["unknown"]})
    assert exc_info.value.status == {"orchestrator": "FAILED"}
    assert exc_info.value.message.startswith("Scenarios ['unknown'] not defined for test it")
    assert runner.ran == []
    verifyZeroInteractions(fab)


def test_orchestrator_bad_restriction_on_later_test_runs_nothing():
    """All tests are checked before any runs, so nothing is run or posted for a bad restriction on a later test."""
    a = str(uuid.uuid4())
    first, second = RecordingTestRunner("first", [a]), RecordingTestRunner("second", [a])
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"first": first, "second": second})
    with pytest.raises(TaskExecutionError) as exc_info:
        orchestrator.run("subi", "fancy", ["first", "second"], fab=fab, scenario_ids={"second": ["typo"]})
    assert exc_info.value.message.startswith("Scenarios ['typo'] not defined for test second")
    assert first.ran == []
    verifyZeroInteractions(fab)


def test_orchestrator_unknown_later_test_runs_nothing():
    a = str(uuid.uuid4())
    first = RecordingTestRunner("first", [a])
    fab: DefaultApi = mock()
    with pytest.raises(TaskExecutionError) as exc_info:
        Orchestrator(test_runners={"first": first}).run("subi", "fancy", ["first", "else"], fab=fab)
    assert exc_info.value.message.startswith("Test else not implemented in")
    assert first.ran == []
    verifyZeroInteractions(fab)


@pytest.mark.parametrize("scenario_ids, message", [
    ({"it": []}, "Scenarios for test it must be a non-empty list without duplicates"),
    ({"it": ["A", "A"]}, "Scenarios for test it must be a non-empty list without duplicates"),
    ({"it": "A"}, "Scenarios for test it must be a list of scenario IDs"),
    (["A"], "Scenario restriction must map test IDs to lists of scenario IDs"),
])
def test_orchestrator_invalid_restriction(scenario_ids, message):
    runner = RecordingTestRunner("it", ["A", "B"])
    fab: DefaultApi = mock()
    with pytest.raises(TaskExecutionError) as exc_info:
        Orchestrator(test_runners={"it": runner}).run("subi", "fancy", ["it"], fab=fab, scenario_ids=scenario_ids)
    assert exc_info.value.status == {"orchestrator": "FAILED"}
    assert exc_info.value.message.startswith(message)
    assert runner.ran == []
    verifyZeroInteractions(fab)
