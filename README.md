# 🎓 ML Course — Портфолио проектов

**Студент:** Николаев Рудольф Евгеньевич  
**Группа:** АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Учебный год:** 2026/2027  
**Репозиторий:** [https://github.com/8Rudolf8/ml-course-nikolaev](https://github.com/8Rudolf8/ml-course-nikolaev)

---

## 📚 Модули курса

| # | Модуль | Тема | Статус | Ссылка |
|---|--------|------|--------|--------|
| 1 | `module-1-titanic` | EDA + бинарная классификация | ✅ Готово | [Открыть](./module-1-titanic/) |
| 2 | `module-2-house-prices` | Предобработка + регрессия | ✅ Готово | [Открыть](./module-2-house-prices/) |
| 3 | `module-3-churn` | Ансамблевые методы (Optuna + SHAP) | ✅ Готово | [Открыть](./module-3-churn/) |

---

## 📊 Сводная таблица результатов

| Модуль | Датасет | Лучшая модель | Основная метрика | Доп. метрики / бонусы | Дата сдачи |
|--------|---------|---------------|------------------|-----------------------|------------|
| **1** | Titanic | ExtraTrees (`balanced`, бонус) / Decision Tree (`gini`) | **ROC-AUC = 0.8781** (DT: **0.8706**) | Accuracy = 0.8659 (DT), F1 = 0.8154, LR AUC = 0.8698 · Бонус: KNN, AdaBoost, PR-кривые | 15.12.26 |
| **2** | House Prices | Stacking (`Ridge+Lasso+ENet+CatBoost`) / Lasso (`α=0.003`) | **R² (log) = 0.9237** (Lasso: **0.9169**) | R² ($) = 0.9270, RMSE = \$21 109, MAE = \$13 687 · Lasso отобрал 92 из 218 признаков | 15.12.26 |
| **3** | Telco Customer Churn | XGBoost (`Optuna`, 45 trials) | **ROC-AUC = 0.8620** (CV: **0.8447**) | Recall = 0.8102, F1 = 0.6386 · Бонус: Isotonic Calibration (Brier = 0.1296, Acc = 0.7984) + SHAP | 15.12.26 |

---

## 📁 Структура репозитория

```text
ml-course-nikolaev/
├── README.md                      # Общее описание курса и сводка результатов
├── .gitignore                     # Исключения служебных файлов
├── module-1-titanic/              # Модуль 1: EDA и бинарная классификация
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                      # train.csv, test.csv, titanic_info.md
│   ├── models/                    # .pkl модели, scaler, le_sex, feature_cols.json, metrics.json
│   └── examples/                  # eda_plots.png, roc_curves.png, confusion_matrices.png
├── module-2-house-prices/         # Модуль 2: Предобработка и регрессия
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                      # train.csv, test.csv, house_prices_info.md
│   ├── models/                    # best_model, lr, ridge, lasso, enet, catboost, scaler, json
│   └── examples/                  # eda_plots.png, predictions_scatter.png, residuals.png
└── module-3-churn/                # Модуль 3: Ансамблевые методы, Optuna и SHAP
    ├── README.md
    ├── notebook.ipynb
    ├── requirements.txt
    ├── data/                      # telco_churn.csv, churn_info.md
    ├── models/                    # best_model, rf, xgb, lgbm, cat, calibrated, scaler, encoders, json
    └── examples/                  # eda_plots.png, roc_curves.png, feature_importance.png, shap_*.png
```
