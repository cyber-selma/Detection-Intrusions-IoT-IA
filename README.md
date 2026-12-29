# Détection des intrusions dans les réseaux IoT par intelligence artificielle


Ce projet porte sur la détection des attaques dans le trafic réseau des objets connectés (IoT) à l'aide de techniques d'apprentissage automatique (Machine Learning), en s'appuyant sur le jeu de données **RT-IoT2022**.

Deux tâches de classification sont étudiées :

- **Classification binaire :** distinction entre le trafic normal et le trafic malveillant.
- **Classification multiclasse :** identification de 12 catégories de trafic réseau.

## Jeu de données

Le projet utilise le jeu de données [RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022), disponible sur le dépôt UCI Machine Learning Repository.

En raison de sa taille, le jeu de données n'est pas inclus dans ce dépôt.

Téléchargez le fichier CSV et placez-le dans le dossier `Dataset/` sous le nom suivant :

`rt-iot2022.csv`

**Caractéristiques du jeu de données :**

- Nombre initial d'enregistrements : 123 117
- Nombre de classes : 12 (3 types de dispositifs au trafic normal et 9 types d'attaques)
- Enregistrements après nettoyage : 117 922
- Doublons supprimés : 5 195
- Nombre de caractéristiques : 68
- Données d'entraînement : 94 337
- Données de test : 23 585
- Répartition entraînement/test : 80 % / 20 %

## Étapes du projet

Le projet est organisé autour des étapes suivantes :

1. **Présentation du jeu de données :** analyse de la distribution des classes, des types de données, des valeurs manquantes et des doublons.
2. **Prétraitement des données :** suppression des caractéristiques inutiles, constantes ou redondantes, et encodage des variables catégorielles.
3. **Division des données :** séparation du jeu de données en ensembles d'entraînement et de test.
4. **Normalisation des caractéristiques :** application de StandardScaler à partir des données d'entraînement.
5. **Entraînement des modèles :** entraînement et comparaison de quatre algorithmes de Machine Learning.
6. **Évaluation des modèles :** analyse des matrices de confusion, de la précision, du rappel, du F1-score et des taux d'erreur.
7. **Comparaison des modèles :** comparaison des performances à l'aide du macro F1-score.
8. **Augmentation des données et validation croisée :** réalisation d'expérimentations complémentaires à l'aide du script dédié.

## Modèles d'apprentissage automatique

Quatre modèles sont utilisés dans ce projet :

- Decision Tree (arbre de décision)
- Random Forest (forêt aléatoire)
- Linear SVM (SGD)
- RBF SVM (entraîné sur un échantillon stratifié de 15 000 enregistrements)

## Résultats obtenus

Le modèle **Random Forest** présente les meilleures performances globales pour les deux tâches de classification.

| Tâche | Modèle | Accuracy | Macro F1 |
|---|---|---:|---:|
| Binaire | Random Forest | 99,86 % | 99,61 % |
| Binaire | Decision Tree | 99,84 % | 99,56 % |
| Binaire | RBF SVM | 97,39 % | 93,46 % |
| Binaire | Linear SVM | 97,31 % | 93,35 % |
| Multiclasse | Random Forest | 99,87 % | 98,93 % |
| Multiclasse | Decision Tree | 99,78 % | 97,72 % |
| Multiclasse | RBF SVM | 98,46 % | 83,58 % |
| Multiclasse | Linear SVM | 97,97 % | 77,36 % |

Pour la classification binaire, le modèle Random Forest obtient également :

- Taux de fausses alertes : 0,87 %
- Taux d'attaques manquées : 0,06 %

### Comparaison finale des modèles

![Tableau comparatif final](Results/comparison/final_comparison_table.png)

## Limites du projet

Quelques limites doivent être prises en compte dans l'interprétation des résultats :

- Deux classes contiennent très peu d'échantillons dans l'ensemble de test (6 et 7), ce qui rend leurs scores individuels moins fiables.
- Les résultats principaux reposent sur une seule séparation entre les données d'entraînement et de test.
- Le modèle RBF SVM a été entraîné sur un échantillon plus réduit. Ce point doit être pris en compte lors de la comparaison avec les autres modèles.

## Installation et exécution

Installez les dépendances nécessaires à l'aide de la commande suivante :

```bash
pip install -r requirements.txt
```

Depuis le répertoire principal du projet, exécutez les scripts dans l'ordre suivant :

```bash
python Notebooks/01_Dataset_Presentation.py
python Notebooks/02_data_preprocessing.py
python Notebooks/03_split_scale.py
python Notebooks/04_feature_scaling.py
python Models/05_model_training.py
python Models/06_model_evaluation.py
python Models/07_model_comparison.py
```

Les expérimentations complémentaires portant sur l'augmentation des données et la validation croisée sont disponibles dans le script suivant :

```bash
python Notebooks/08_augmentation_cv.py
```

## Structure du projet

```text
Detection-Intrusions-IoT-IA/
│
├── Dataset/
│
├── Interface/
│
├── Models/
│   ├── 05_model_training.py
│   ├── 06_model_evaluation.py
│   ├── 07_model_comparison.py
│   └── Modèles entraînés (.joblib)
│
├── Notebooks/
│   ├── 01_Dataset_Presentation.py
│   ├── 02_data_preprocessing.py
│   ├── 03_split_scale.py
│   ├── 04_feature_scaling.py
│   └── 08_augmentation_cv.py
│
├── Results/
│   ├── augmentation/
│   ├── comparison/
│   ├── evaluation/
│   ├── figures/
│   └── tables/
│
├── .gitignore
├── requirements.txt
├── README.md
├── RAPPORT.pdf
└── Presentation.pdf
```

## Références

Sharmila et Nagapadma (2023). RT-IoT2022.

[UCI Machine Learning Repository – RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022)

## Équipe du projet

- Amina Bounnah
- Romaissa Boulkherachef
- Selma Harboula
- Douaa Meriche
- Khawla Boudjedjou
- Meriem Bouchenine
