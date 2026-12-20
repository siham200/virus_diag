"""
main.py
Point d'entree du projet virus_diag.
Le systeme complet est construit avec le Design Pattern Builder.
"""

import os
import pickle
from pipeline.trainer import build_virus_diagnosis_system


def main():
    print("=" * 70)
    print("SYSTEME DE DIAGNOSTIC CLINIQUE - VIRUS_DIAG")
    print("Construction avec le Design Pattern Builder")
    print("=" * 70)

    data_path = "data/patient_data.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Fichier introuvable : {data_path}")

    # 1. Construire le systeme progressivement via le Builder
    system = build_virus_diagnosis_system(
        data_path=data_path,
        target_column="infected",
        test_size=0.2,
        random_state=42,
        save_path="models/trained_model.pkl"
    )

    # 2. Entrainer et evaluer le systeme
    system.train()

    print("\nRESUME DES PERFORMANCES")
    for name, value in system.metrics.items():
        if name != "confusion_matrix":
            print(f"{name}: {value:.4f}")
    print("Matrice de confusion :", system.metrics["confusion_matrix"])

    # 3. Diagnostiquer des patients (donnees brutes)
    # Ordre : age, temperature, toux, fatigue, mal_de_gorge, congestion
    # Les valeurs binaires sont 0 ou 1, comme dans le dataset.
    print("\nDIAGNOSTIC DE NOUVEAUX PATIENTS")
    patients = [
        [45, 38.5, 1, 1, 1, 1],
        [25, 37.0, 0, 0, 0, 0]
    ]
    for patient in patients:
        details = system.diagnose_with_details([patient])
        print(
            f"Patient {patient} -> {details['diagnostic']} "
            f"(probabilite infection : {details['probabilite_infection']:.2%})"
        )

    # 4. Verifier le bundle sauvegarde
    model_path = "models/trained_model.pkl"
    if os.path.exists(model_path):
        with open(model_path, "rb") as file:
            bundle = pickle.load(file)
        print("\nBundle sauvegarde :")
        print("-", bundle["model"].__class__.__name__)
        print("-", bundle["preprocessor"].__class__.__name__)

    print("\nPipeline termine avec succes.")


if __name__ == "__main__":
    main()
