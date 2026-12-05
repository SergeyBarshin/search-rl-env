import pathlib
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "gcp"))
import reconcile_l4


class ReconcileTests(unittest.TestCase):
    def reconcile(self, rows):
        env = dict(BUDGET_USD="1", IMAGE_URI="image", INPUT_SHA256="hash", BUCKET="b", RUN_ID="job")
        job = dict(uid="uid", name="job", status={"state": "FAILED"},
                   taskGroups=[dict(taskSpec=dict(environment=dict(variables=env)))])
        task = {"status": {"statusEvents": [{"description": "attempt interrupted"}]}}
        mlflow = MagicMock()
        client = mlflow.MlflowClient.return_value
        client.get_run.return_value.data.tags = {}
        argv = ["cmd", "--project", "p", "--job-id", "job", "--billing-table", "p.d.t",
                "--mlflow-run-id", "run"]
        with patch.dict(sys.modules, mlflow=mlflow), patch.object(sys, "argv", argv), patch.object(
            reconcile_l4, "cloud_json", side_effect=[job, task, rows]
        ):
            reconcile_l4.main()
        manifest = client.log_dict.call_args.args[1]
        self.assertEqual(manifest["attempt_history"], task["status"])
        return client

    def test_pending_export(self):
        client = self.reconcile([])
        client.log_metric.assert_not_called()
        client.set_tag.assert_called_with("run", "billing.status", "pending_export")

    def test_failed_job_has_exported_cost(self):
        client = self.reconcile([dict(currency="USD", net_cost="0.05"),
                                 dict(currency="USD", net_cost="0.01")])
        self.assertAlmostEqual(client.log_metric.call_args.args[2], 0.06)
