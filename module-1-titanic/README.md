# 🚢 Module 1 — Titanic: EDA и бинарная классификация

**Автор:** Николаев Рудольф Евгеньевич, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 15.12.26  
**Репозиторий:** [https://github.com/8Rudolf8/ml-course-nikolaev](https://github.com/8Rudolf8/ml-course-nikolaev)

---

## 🎯 Описание проекта

Модуль посвящён сквозному решению задачи бинарной классификации выживаемости пассажиров лайнера «Титаник» (датасет Kaggle `Titanic`, `891` обучающая и `418` тестовых записей) с воспроизводимой фиксацией `RANDOM_STATE = 777`.

Ключевые этапы пайплайна в [notebook.ipynb](notebook.ipynb):
- **Аудит и EDA:** анализ пропусков (`Cabin` 77.1%, `Age` 19.9%, `Embarked` 0.2%), дисбаланса классов (38.4% выживших), распределений и корреляций в 6-панельной сводке [examples/eda_plots.png](examples/eda_plots.png).
- **Предобработка и Feature Engineering:** групповая медианная импутация `Age` по `(Pclass, Sex)`, импутация `Embarked` модой (`S`), удаление `Cabin`, создание признаков `Family_Size`, `Is_Alone`, `Age_Group` и индивидуального тарифа **`Fare_Per_Person = Fare / Family_Size`**, кодирование `Sex` через `LabelEncoder` и `Embarked` через One-Hot (`drop_first=True`) — итоговый вектор из **11 признаков**.
- **Обучение без утечки данных:** стратифицированное разбиение `80/20` (`712 / 179`), подгонка `StandardScaler` строго на `X_train`, обучение и сопоставление пяти классификаторов разных семейств (`LogisticRegression`, `DecisionTree`, `KNN`, `AdaBoost`, `ExtraTrees`).
- **Оценка, интерпретация и инференс:** матрицы ошибок ([examples/confusion_matrices.png](examples/confusion_matrices.png)), совместные кривые ROC-AUC и Precision–Recall ([examples/roc_curves.png](examples/roc_curves.png)), разбор весов LR и правил дерева, функция `predict_passenger(...)` и проверка удалённой загрузки артефактов из GitHub через `np.allclose`.

---

## 📊 Результаты моделей (тестовая выборка, 20%, `stratify=y`)

| Модель | Тип признаков | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** (`C=0.5`) | Scaled | 0.8324 | 0.8000 | 0.7536 | 0.7761 | 0.8698 | 0.8586 |
| **DecisionTree** (`max_depth=4, min_samples_leaf=4`) | Unscaled | **0.8659** | **0.8689** | 0.7681 | **0.8154** | 0.8706 | 0.8320 |
| **KNN** (`n_neighbors=11, weights="distance"`) | Scaled | 0.8268 | 0.8167 | 0.7101 | 0.7597 | 0.8526 | 0.8320 |
| **AdaBoost** (`n_estimators=100, lr=0.5`) | Unscaled | 0.8324 | 0.8095 | 0.7391 | 0.7727 | 0.8719 | 0.8582 |
| **ExtraTrees** (`n_estimators=200, max_depth=6, balanced`) | Unscaled | 0.8380 | 0.7941 | **0.7826** | 0.7883 | **0.8781** | **0.8758** |

> **Итог сравнения:** `DecisionTree` обеспечивает наивысшую точность при пороге 0.5 (**Accuracy = 0.8659**, **F1 = 0.8154**), а ансамбль `ExtraTrees` лидирует по интегральному ранжированию (**ROC-AUC = 0.8781**, **PR-AUC = 0.8758**) и полноте (**Recall = 0.7826**). Признак `Fare_Per_Person` стал 4-м по значимости в дереве решений (`0.1145`) и сильнейшим положительным фактором в логистической регрессии (`+0.2464`).

---

## 🚀 Быстрый старт (загрузка модели из репозитория)

Установите зависимости из [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

Загрузка обученного классификатора `ExtraTrees`, кодировщика пола `LabelEncoder` и списка признаков напрямую с GitHub для прогноза нового пассажира:

```python
import json
from io import BytesIO
import joblib
import pandas as pd
import requests

BASE_URL = "https://raw.githubusercontent.com/8Rudolf8/ml-course-nikolaev/main/module-1-titanic"

et_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/et_model.pkl", timeout=15).content))
le_sex = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/le_sex.pkl", timeout=15).content))
feature_cols = json.loads(requests.get(f"{BASE_URL}/models/feature_cols.json", timeout=15).text)


def predict_passenger(pclass, sex, age, sibsp, parch, fare, embarked):
    family_size = sibsp + parch + 1
    row = {
        "Pclass": pclass,
        "Sex_Encoded": int(le_sex.transform([sex])[0]),
        "Age": float(age),
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": float(fare),
        "Family_Size": family_size,
        "Is_Alone": int(family_size == 1),
        "Fare_Per_Person": float(fare) / family_size,
        "Embarked_Q": int(embarked == "Q"),
        "Embarked_S": int(embarked == "S"),
    }
    X_new = pd.DataFrame([row], columns=feature_cols)
    prob = float(et_model.predict_proba(X_new)[0, 1])
    pred = int(et_model.predict(X_new)[0])
    return {"prediction": pred, "survival_probability": round(prob, 4)}


print(predict_passenger(pclass=1, sex="female", age=28, sibsp=1, parch=0, fare=120.0, embarked="C"))
```

---

## 📁 Структура модуля

```text
module-1-titanic/
├── README.md                        # Описание модуля, метрики и пример быстрого старта
├── notebook.ipynb                   # Полный исполненный ноутбук исследования (14 разделов)
├── requirements.txt                 # Зафиксированные версии Python-библиотек
├── data/
│   ├── train.csv                    # Обучающая выборка Titanic (891 × 12)
│   ├── test.csv                     # Тестовая выборка Titanic (418 × 11)
│   └── titanic_info.md              # Справочник столбцов и особенностей датасета
├── examples/
│   ├── eda_plots.png                # 6-панельный разведочный анализ данных (EDA)
│   ├── confusion_matrices.png       # Матрицы ошибок 5 моделей и сводная диаграмма метрик
│   └── roc_curves.png               # Совместные кривые ROC-AUC и Precision–Recall
└── models/
    ├── lr_model.pkl                 # Обученная LogisticRegression
    ├── dt_model.pkl                 # Обученная DecisionTreeClassifier
    ├── knn_model.pkl                # Обученная KNeighborsClassifier
    ├── ada_model.pkl                # Обученная AdaBoostClassifier
    ├── et_model.pkl                 # Обученная ExtraTreesClassifier
    ├── scaler.pkl                   # StandardScaler, обученный строго на X_train
    ├── le_sex.pkl                   # LabelEncoder для кодирования признака Sex
    ├── feature_cols.json            # Точный порядок 11 признаков модели
    └── metrics.json                 # Паспорт метрик и метаданные обучения (15.12.26)
```
