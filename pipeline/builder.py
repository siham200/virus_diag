"""
pipeline/builder.py

Implementation du Design Pattern Builder pour construire progressivement
le systeme complet de diagnostic viral.
"""

from core.logistic_regression import LogisticRegressionModel
from pipeline.evaluator import Evaluator
from pipeline.clinical_predictor import ClinicalPredictor
from pipeline.trainer import Trainer
from utils.preprocessing import DataPreprocessor


class VirusDiagnosisSystem:
    """Objet final construit par VirusModelBuilder."""

    def __init__(self, trainer, target_column="infected",
                 save_path="models/trained_model.pkl"):
        self.trainer = trainer
        self.target_column = target_column
        self.save_path = save_path
        self.evaluator = None
        self.predictor = None
        self.metrics = None
        self.is_trained = False

    @property
    def model(self):
        return self.trainer.model

    @property
    def preprocessor(self):
        return self.trainer.preprocessor

    def train(self):
        """Execute le chargement, le preprocessing, l'entrainement et la sauvegarde."""
        self.trainer.run(
            target_column=self.target_column,
            save_path=self.save_path
        )
        self.is_trained = True
        self.evaluator = Evaluator(
            model=self.model,
            target_names=["Sain", "Infecte"]
        )
        self.metrics = self.evaluator.evaluate(
            self.trainer.X_test,
            self.trainer.y_test
        )
        self.predictor = ClinicalPredictor(
            trained_model=self.model,
            preprocessor=self.preprocessor
        )
        return self

    def evaluate(self, verbose=True):
        """Recalcule l'evaluation sur le jeu de test."""
        self._check_trained()
        self.metrics = self.evaluator.evaluate(
            self.trainer.X_test,
            self.trainer.y_test,
            verbose=verbose
        )
        return self.metrics

    def diagnose(self, patient_data):
        """Retourne le diagnostic d'un patient a partir de donnees brutes."""
        self._check_trained()
        return self.predictor.diagnose(patient_data)

    def diagnose_with_details(self, patient_data):
        self._check_trained()
        return self.predictor.diagnose_with_details(patient_data)

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError(
                "Le systeme n'est pas entraine. Appelez system.train() d'abord."
            )


class VirusModelBuilder:
    """
    Builder concret : configure chaque composant, puis construit
    un objet VirusDiagnosisSystem complet.
    """

    def __init__(self):
        self._data_path = "data/patient_data.csv"
        self._test_size = 0.2
        self._random_state = 42
        self._target_column = "infected"
        self._save_path = "models/trained_model.pkl"
        self._model = LogisticRegressionModel(
            C=1.0, max_iter=1000, random_state=42
        )
        self._preprocessor = DataPreprocessor()

    def set_data_path(self, data_path):
        self._data_path = data_path
        return self

    def set_model(self, model):
        if model is None:
            raise ValueError("Le modele ne peut pas etre None.")
        self._model = model
        return self

    def set_preprocessor(self, preprocessor):
        if preprocessor is None:
            raise ValueError("Le preprocesseur ne peut pas etre None.")
        self._preprocessor = preprocessor
        return self

    def set_test_size(self, test_size):
        if not 0 < test_size < 1:
            raise ValueError("test_size doit etre compris entre 0 et 1.")
        self._test_size = test_size
        return self

    def set_random_state(self, random_state):
        self._random_state = random_state
        return self

    def set_target_column(self, target_column):
        if not target_column:
            raise ValueError("La colonne cible doit etre renseignee.")
        self._target_column = target_column
        return self

    def set_save_path(self, save_path):
        self._save_path = save_path
        return self

    def build(self):
        """Assemble les composants et retourne le produit final."""
        trainer = Trainer(
            model=self._model,
            data_path=self._data_path,
            test_size=self._test_size,
            random_state=self._random_state,
            preprocessor=self._preprocessor
        )
        return VirusDiagnosisSystem(
            trainer=trainer,
            target_column=self._target_column,
            save_path=self._save_path
        )
