# Exercice : Design Pattern Builder

## Objectif

Refactoriser la construction du pipeline IA de `virus_diag` avec le patron de conception **Builder**.

## Classes

- **VirusModelBuilder** : configure et assemble progressivement les composants du pipeline.
- **VirusDiagnosisSystem** : produit final construit par le Builder. Il expose les operations d'entrainement, d'evaluation et de diagnostic.

## Architecture

```text
VirusModelBuilder
  |-- set_data_path()
  |-- set_model()
  |-- set_preprocessor()
  |-- set_test_size()
  |-- set_random_state()
  |-- set_target_column()
  |-- set_save_path()
  |
  \-- build()
        |
        v
VirusDiagnosisSystem
  |-- Trainer
  |-- Evaluator (apres entrainement)
  \-- ClinicalPredictor (apres entrainement)
```

## Execution

Depuis la racine du depot :

```bash
python main.py
```

Le programme construit le systeme, charge les donnees, separe train/test, ajuste le preprocesseur uniquement sur train, entraine le modele, sauvegarde le bundle, calcule les metriques et effectue deux diagnostics de demonstration.

## Exemple de configuration personnalisee

```python
from pipeline.builder import VirusModelBuilder
from core.logistic_regression import LogisticRegressionModel
from utils.preprocessing import DataPreprocessor

system = (
    VirusModelBuilder()
    .set_data_path("data/patient_data.csv")
    .set_model(LogisticRegressionModel(C=1.0, max_iter=1000))
    .set_preprocessor(DataPreprocessor())
    .set_test_size(0.2)
    .set_random_state(42)
    .set_target_column("infected")
    .set_save_path("models/trained_model.pkl")
    .build()
)

system.train()
print(system.metrics)
print(system.diagnose_with_details([[45, 38.5, 1, 8, 1, 1]]))
```

## Role du Builder

Le Builder separe la **construction** du systeme de son **utilisation**. Chaque methode `set_...` configure un element et retourne le Builder pour permettre l'enchainement des appels. La methode `build()` assemble les composants et retourne l'objet final `VirusDiagnosisSystem`.

Le Builder n'effectue pas lui-meme l'entrainement : celui-ci est lance ensuite avec `system.train()`.
