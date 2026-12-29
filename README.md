# AI for Intrusion Detection in IoT Networks

A machine learning project focused on detecting attacks in IoT network traffic using the **RT-IoT2022** dataset.

The project covers two classification tasks:

- **Binary classification:** Normal vs Attack.
- **Multi-class classification:** Identification of 12 traffic classes.

## Dataset

The project uses [RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022), available from the UCI Machine Learning Repository.

The dataset is not included in this repository because of its size.

Download the CSV file and place it inside the `Dataset/` folder as:

`rt-iot2022.csv`

**Dataset overview:**
- Original records: 123,117
- Classes: 12 (3 normal device types and 9 attack types)
- Records after cleaning: 117,922
- Duplicates removed: 5,195
- Features: 68
- Training records: 94,337
- Test records: 23,585
- Train/test split: 80/20

## Project Pipeline

The project includes the following stages:

1. **Dataset presentation:** Explore class distribution, data types, missing values and duplicates.
2. **Preprocessing:** Remove unnecessary, constant and redundant features, and encode categorical variables.
3. **Data splitting:** Divide the dataset into training and testing sets.
4. **Feature scaling:** Apply StandardScaler using the training data.
5. **Model training:** Train and compare four machine learning models.
6. **Model evaluation:** Analyze confusion matrices, precision, recall, F1-score and error rates.
7. **Model comparison:** Compare model performance using macro F1-score.
8. **Augmentation and cross-validation:** Additional experiments using the augmentation and cross-validation script.

## Machine Learning Models

Four models are used:

- Decision Tree
- Random Forest
- Linear SVM (SGD)
- RBF SVM (trained on a stratified sample of 15,000 records)

## Results

Random Forest achieved the best overall performance in both classification tasks.

| Task | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Binary | Random Forest | 99.86% | 99.61% |
| Binary | Decision Tree | 99.84% | 99.56% |
| Binary | RBF SVM | 97.39% | 93.46% |
| Binary | Linear SVM | 97.31% | 93.35% |
| Multi-class | Random Forest | 99.87% | 98.93% |
| Multi-class | Decision Tree | 99.78% | 97.72% |
| Multi-class | RBF SVM | 98.46% | 83.58% |
| Multi-class | Linear SVM | 97.97% | 77.36% |

For binary classification, Random Forest achieved:

- False alarm rate: 0.87%
- Missed attack rate: 0.06%

### Final Model Comparison

![Final comparison](Results/comparison/final_comparison_table.png)

## Limitations

- Two classes contain very few test samples (6 and 7), making their individual scores less reliable.
- The main results are based on a single train/test split.
- RBF SVM was trained on a smaller sample, which should be considered when comparing its results with the other models.

## How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the main scripts from the project root in the following order:

```bash
python Notebooks/01_Dataset_Presentation.py
python Notebooks/02_data_preprocessing.py
python Notebooks/03_split_scale.py
python Notebooks/04_feature_scaling.py
python Models/05_model_training.py
python Models/06_model_evaluation.py
python Models/07_model_comparison.py
```

The additional augmentation and cross-validation experiments are available in:

```bash
python Notebooks/08_augmentation_cv.py
```

## Project Structure

```text
AI_IoT_Intrusion_Detection/
│
├── Dataset/
│
├── Interface/
│
├── Models/
│   ├── 05_model_training.py
│   ├── 06_model_evaluation.py
│   ├── 07_model_comparison.py
│   └── Trained models (.joblib)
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

## References

Sharmila and Nagapadma (2023). RT-IoT2022.

[UCI Machine Learning Repository – RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022)

## Team

- Amina Bounnah
- Romaissa Boulkherachef
- Selma Harboula
- Douaa Meriche
- Khawla Boudjedjou
- Meriem Bouchenine