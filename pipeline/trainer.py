"""
pipeline/trainer.py
Responsabilite : entrainer un modele d'IA a partir des donnees patients.
La configuration complete du systeme peut etre creee avec VirusModelBuilder.
"""

import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.preprocessing import DataPreprocessor


class Trainer:
    """Composant responsable du chargement, de la preparation et de l'entrainement."""

    def __init__(self, model, data_path="data/patient_data.csv",
                 test_size=0.2, random_state=42, preprocessor=None):
        self.model = model
        self.data_path = data_path
        self.test_size = test_size
        self.random_state = random_state
        self.preprocessor = preprocessor if preprocessor is not None else DataPreprocessor()
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.label_encoder = None

    def load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Fichier introuvable : {self.data_path}")
        df = pd.read_csv(self.data_path)
        print(f"Donnees chargees : {df.shape[0]} lignes, {df.shape[1]} colonnes.")
        return df

    def prepare_data(self, df, target_column="infected"):
        if target_column not in df.columns:
            raise ValueError(f"La colonne cible '{target_column}' n'existe pas.")
        X, y = df.drop(columns=[target_column]), df[target_column]

        if y.dtype == "object":
            from sklearn.preprocessing import LabelEncoder
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y)
        else:
            self.label_encoder = None

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=y
        )
        print("Ajustement du preprocesseur sur les donnees train...")
        self.X_train = self.preprocessor.fit_transform(self.X_train)
        self.X_test = self.preprocessor.transform(self.X_test)
        print(f"Donnees preparees : train={self.X_train.shape}, test={self.X_test.shape}")

    def train(self):
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("Appelez prepare_data() avant train().")
        print(f"Entrainement de {self.model.__class__.__name__}...")
        self.model.fit(self.X_train, self.y_train)
        print("Modele entraine avec succes.")
        return self.model

    def save_model(self, path="models/trained_model.pkl"):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        bundle = {
            "model": self.model,
            "preprocessor": self.preprocessor,
            "label_encoder": self.label_encoder,
            "feature_names": self.preprocessor.get_feature_names()
        }
        with open(path, "wb") as file:
            pickle.dump(bundle, file)
        print(f"Modele et preprocesseur sauvegardes dans : {path}")

    def run(self, target_column="infected", save_path="models/trained_model.pkl"):
        """Pipeline historique conserve pour assurer la compatibilite."""
        df = self.load_data()
        self.prepare_data(df, target_column=target_column)
        self.train()
        self.save_model(path=save_path)
        return self.model


def build_virus_diagnosis_system(data_path="data/patient_data.csv",
                                 target_column="infected", test_size=0.2,
                                 random_state=42,
                                 save_path="models/trained_model.pkl"):
    """Construit le systeme via le Builder (import local pour eviter les cycles)."""
    from pipeline.builder import VirusModelBuilder
    return (
        VirusModelBuilder()
        .set_data_path(data_path)
        .set_target_column(target_column)
        .set_test_size(test_size)
        .set_random_state(random_state)
        .set_save_path(save_path)
        .build()
    )
