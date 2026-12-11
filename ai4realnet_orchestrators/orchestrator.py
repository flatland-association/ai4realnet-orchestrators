import os
import traceback
from typing import Dict, List, Optional

from fab_clientlib import Configuration, ApiClient, DefaultApi, ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner, \
    ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest

from ai4realnet_orchestrators.fab_oauth_utils import backend_application_flow
from ai4realnet_orchestrators.test_runner import TestRunner

FAB_API_URL = os.environ.get("FAB_API_URL")
CLIENT_ID = os.environ.get("CLIENT_ID", 'fab-client-credentials')
CLIENT_SECRET = os.environ.get("CLIENT_SECRET")
TOKEN_URL = os.environ.get("TOKEN_URL", "https://keycloak.flatland.cloud/realms/flatland/protocol/openid-connect/token")


class TaskExecutionError(Exception):
    def __init__(self, message: str, status: Dict):
        super().__init__(message)
        self.message = message
        self.status = status


class Orchestrator:
    def __init__(self, test_runners: Dict[str, TestRunner] = None):
        self.test_runners = test_runners or {}

    def run(
            self, submission_id: str, submission_data_url: str, tests: List[str] = None, fab: DefaultApi = None,
            scenario_ids: Dict[str, List[str]] = None,
    ):
        """
        In general, no need to override.

        Parameters
        ----------
        submission_id : str
          passed for logging/temp file names.
        submission_data_url
          submission data url specifying the submission to be evaluated in the test.
        tests : List[str]
          singleton list containing test_id
        fab : DefaultApi
          re-use FAB API client. Used in testing.
        scenario_ids : Dict[str, List[str]]
          optional map from test_id to the scenario IDs to run; a test without a key runs all its scenarios.
          Checked for all tests before any test runs: a non-empty list of distinct scenario IDs the test's runner
          defines.
        """
        try:
            # check all tests before running any, so a bad test or restriction can't leave partial results behind
            self._check_tests(tests, scenario_ids)
            for test_id in tests:
                test_runner = self.test_runners[test_id]
                requested = (scenario_ids or {}).get(test_id)
                test_runner.init(submission_data_url=submission_data_url, submission_id=submission_id)
                # pass scenario_ids only when restricted, so run() overrides without the parameter keep working unrestricted
                results = test_runner.run(scenario_ids=requested) if requested is not None else test_runner.run()
                print(results)

                if fab is None:
                    token = backend_application_flow(CLIENT_ID, CLIENT_SECRET, TOKEN_URL)
                    print(token)

                    fab = DefaultApi(ApiClient(configuration=Configuration(host=FAB_API_URL, access_token=token["access_token"])))

                # could also be sent at once, but this way we get continuous updates
                if len(results) > 0:
                    fab.results_submissions_submission_id_tests_test_ids_post(
                        submission_id=submission_id,
                        test_ids=[test_id],
                        results_submissions_submission_id_tests_test_ids_post_request=ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest(
                            data=[
                                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                                    scenario_id=scenario_id,
                                    scores={key: value},
                                )
                                for scenario_id, key, value in results
                            ]
                        ),
                    )
            return {"status": "SUCCESS", "message": f"Run submission {submission_id} for test {tests} on submission data URL {submission_data_url}"}
        except BaseException as e:
            if isinstance(e, TaskExecutionError):
                raise e
            raise TaskExecutionError(
                status={"orchestrator": "FAILED"},
                message=f"Run submission {submission_id} for test {tests} on submission data URL {submission_data_url} failed with {e}, {traceback.format_exc()}",
            )

    def _check_tests(self, tests: List[str], scenario_ids: Optional[Dict[str, List[str]]]) -> None:
        """
        Raises `TaskExecutionError` for a test without runner, or a malformed, empty or duplicate restriction or
        one naming scenarios the test's runner doesn't define.
        """
        for test_id in tests:
            if not self.test_runners.get(test_id):
                raise TaskExecutionError(
                    status={"orchestrator": "FAILED"},
                    message=f"Test {test_id} not implemented in {self}",
                )
        if scenario_ids is None:
            return
        if not isinstance(scenario_ids, dict):
            raise TaskExecutionError(
                status={"orchestrator": "FAILED"},
                message=f"Scenario restriction must map test IDs to lists of scenario IDs, got {scenario_ids!r}",
            )
        for test_id in tests:
            requested = scenario_ids.get(test_id)
            if requested is None:
                continue
            if not isinstance(requested, list) or not all(isinstance(scenario_id, str) for scenario_id in requested):
                raise TaskExecutionError(
                    status={"orchestrator": "FAILED"},
                    message=f"Scenarios for test {test_id} must be a list of scenario IDs, got {requested!r}",
                )
            if not requested or len(set(requested)) != len(requested):
                raise TaskExecutionError(
                    status={"orchestrator": "FAILED"},
                    message=f"Scenarios for test {test_id} must be a non-empty list without duplicates, got {requested}",
                )
            unknown = [scenario_id for scenario_id in requested if scenario_id not in self.test_runners[test_id].scenario_ids]
            if unknown:
                raise TaskExecutionError(
                    status={"orchestrator": "FAILED"},
                    message=f"Scenarios {unknown} not defined for test {test_id} in {self}",
                )
