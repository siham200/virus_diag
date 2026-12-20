"""Tests automatiques du Design Pattern Builder."""

import os
import unittest

from pipeline.builder import VirusModelBuilder, VirusDiagnosisSystem
from core.logistic_regression import LogisticRegressionModel
from utils.preprocessing import DataPreprocessor


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "patient_data.csv")


class VirusModelBuilderTests(unittest.TestCase):

    def test_builder_returns_final_system(self):
        builder = VirusModelBuilder()
        self.assertIs(builder.set_test_size(0.2), builder)
        system = builder.build()
        self.assertIsInstance(system, VirusDiagnosisSystem)

    def test_builder_accepts_custom_components(self):
        model = LogisticRegressionModel(C=1.0, max_iter=1000)
        preprocessor = DataPreprocessor()

        system = (
            VirusModelBuilder()
            .set_data_path(DATA_PATH)
            .set_model(model)
            .set_preprocessor(preprocessor)
            .set_test_size(0.2)
            .set_random_state(42)
            .set_target_column("infected")
            .build()
        )

        self.assertIs(system.model, model)
        self.assertIs(system.preprocessor, preprocessor)

    def test_invalid_test_size_is_rejected(self):
        with self.assertRaises(ValueError):
            VirusModelBuilder().set_test_size(1.5)

    def test_complete_pipeline_trains_and_diagnoses(self):
        self.assertTrue(os.path.isfile(DATA_PATH), "Dataset CSV introuvable.")

        system = (
            VirusModelBuilder()
            .set_data_path(DATA_PATH)
            .set_target_column("infected")
            .set_test_size(0.2)
            .set_random_state(42)
            .set_save_path(os.path.join(PROJECT_ROOT, "models", "ci_test_model.pkl"))
            .build()
        )

        system.train()

        self.assertTrue(system.is_trained)
        self.assertIn("accuracy", system.metrics)
        self.assertIn("f1_score", system.metrics)

        result = system.diagnose_with_details([[45, 38.5, 1, 1, 1, 1]])
        self.assertIn(result["diagnostic"], ("Sain", "Infecté"))
        self.assertGreaterEqual(result["probabilite_infection"], 0.0)
        self.assertLessEqual(result["probabilite_infection"], 1.0)


if __name__ == "__main__":
    unittest.main()
