# AI for Intrusion Detection in IoT Networks

Machine learning models to detect attacks in IoT network traffic, trained and evaluated on the **RT-IoT2022** dataset. Two tasks are solved: **binary** classification (Normal vs Attack) and **multi-class** classification (12 traffic types).

## Dataset
The dataset is not included in this repository (too large). Download **RT-IoT2022** from https://archive.ics.uci.edu/dataset/942/rt-iot2022 and save the CSV file as `Dataset/rt-iot2022.csv`.

- 123,117 records and 12 classes (3 normal device types, 9 attack types)
- After cleaning: 117,922 records (5,195 duplicates removed), 68 features
- Split: 94,337 training rows and 23,585 test rows (80/20, stratified, `random_state=42`)

## Pipeline
1. **Presentation**: class distribution, data types, missing values, duplicates
2. **Cleaning**: row-index column, constant and redundant features removed, `proto` and `service` one-hot encoded
3. **Split**: stratified train/test split, correlated features removed using the training set only
4. **Scaling**: StandardScaler fitted on the training set only (binary columns left unchanged)
5. **Training**: Decision Tree, Random Forest, Linear SVM (SGD), RBF SVM (trained on a 15,000-row stratified sample)
6. **Evaluation**: confusion matrices, per-class precision/recall/F1, false alarm and missed attack rates
7. **Comparison**: ranking of the models by macro F1-score

## Results (test set)

| Task | Model | Accuracy | F1 (macro) | Train time (s) |
|---|---|---|---|---|
| Binary | Random Forest | 0.9986 | 0.9961 | 5.45 |
| Binary | Decision Tree | 0.9984 | 0.9956 | 3.66 |
| Binary | SVM (RBF, 15k sample) | 0.9739 | 0.9346 | 1.20 |
| Binary | Linear SVM | 0.9731 | 0.9335 | 0.91 |
| Multi-class | Random Forest | 0.9987 | 0.9893 | 4.55 |
| Multi-class | Decision Tree | 0.9978 | 0.9772 | 2.06 |
| Multi-class | SVM (RBF, 15k sample) | 0.9846 | 0.8358 | 2.27 |
| Multi-class | Linear SVM | 0.9797 | 0.7736 | 6.69 |

Random Forest is the best model in both tasks. In the binary task it produces a false alarm rate of 0.87% and misses 0.06% of attacks.

![Final comparison](Results/comparison/final_comparison_table.png)

## Limitations
- Two classes are tiny (6 and 7 test rows), so their scores are unstable.
- Results come from a single train/test split, without cross-validation.
- The RBF SVM was trained on a sample, so it is not directly comparable with the other models.

## How to run
Install the libraries:

    pip install -r requirements.txt

Then run the scripts in this order, from the project root:

    python Notebooks\01_Dataset_Presentation.py
    python Notebooks\02_data_preprocessing.py
    python Notebooks\03_split_scale.py
    python Notebooks\04_feature_scaling.py
    python Models\05_model_training.py
    python Models\06_model_evaluation.py
    python Models\07_model_comparison.py

## Structure
- `Dataset/`: raw and processed data (not tracked)
- `Notebooks/`: presentation, cleaning, split and scaling scripts
- `Models/`: training, evaluation and comparison scripts (trained models are not tracked)
- `Results/`: tables and figures used in the report

## Dataset reference
RT-IoT2022, Sharmila and Nagapadma (2023), UCI Machine Learning Repository, licence CC BY 4.0. Check the exact citation on the dataset page.

## Team
Amina Bounnah 

Romaissa Boulkherachef

Selma Harboula

Douaa Meriche

Khawla Boudjedjou

Meriem Bouchenine
