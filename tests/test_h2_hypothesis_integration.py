import unittest

from src import run_pipeline as rp
from src.evaluation import hypothesis_tests_debt


class H2HypothesisIntegrationTests(unittest.TestCase):

    def test_pipeline_uses_debt_hypothesis(self):
        spec = rp.load()

        step = next(
            s for s in spec["steps"]
            if s["name"] == "hypothesis"
        )

        self.assertEqual(
            step["commands"],
            [
                "src.features.h2_team --execute",
                "src.evaluation.hypothesis_tests_debt "
                "{out}/hypothesis.json "
                "--h2-path data/processed/h2_team_20261206.parquet"
            ],
        )

    def test_hypothesis_does_not_use_test_period(self):
        spec = rp.load()

        step = next(
            s for s in spec["steps"]
            if s["name"] == "hypothesis"
        )

        self.assertFalse(step["uses_test"])

        for path in step["requires"]:
            self.assertNotIn("data/final", path)
            self.assertNotIn("test_2022", path)

    def test_debt_hypothesis_module_is_available(self):
        self.assertTrue(
            callable(hypothesis_tests_debt.main)
        )


if __name__ == "__main__":
    unittest.main()