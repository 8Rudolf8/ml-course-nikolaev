# 📉 Module 3 — Customer Churn: Ансамблевые методы

**Автор:** Николаев Рудольф Евгеньевич, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 15.12.26  
**Репозиторий:** [https://github.com/8Rudolf8/ml-course-nikolaev](https://github.com/8Rudolf8/ml-course-nikolaev)

---

## 🎯 Описание проекта

Полный конвейер прогнозирования оттока абонентов телекоммуникационного оператора на датасете **IBM / Kaggle Telco Customer Churn** (7 043 клиента, 21 исходный столбец, дисбаланс `73.46%` против `26.54%`, `RANDOM_STATE = 314`): приведение `TotalCharges` к числовому типу с медианным заполнением 11 пробельных записей, конструирование **7 доменных признаков** (4 базовых: `TenureYears`, `AvgMonthlyCharge`, `IsNewClient`, `HasMultipleServices` и 3 авторских: `ServicesPerDollar`, `IsAutoPay`, `HasFiberNoSecurity` → итого **26 признаков**), кодирование категорий (`LabelEncoder`), стратифицированное разбиение 80/20 с учётом дисбаланса (`scale_pos_weight = 2.7686`), сравнение 4 обязательных ансамблей (`Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`), байесовская оптимизация **XGBoost через Optuna TPE (45 trials, 5-fold CV)**, бонусная **изотоническая калибровка вероятностей** (`CalibratedClassifierCV`) с расчётом кривой бизнес-ROI по порогам и полная интерпретация на основе **TreeSHAP** (Summary, Bar, Waterfall для клиента максимального риска `5240-IJOQT` и 2 Dependence Plots).

## 📊 Результаты моделей (тестовая выборка, 20%, `stratify=y`)

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Время |
|--------|----------|-----------|--------|----|---------|--------|-------|-------|
| Random Forest (`n=220, d=8, balanced`) | 0.7615 | 0.5343 | 0.7914 | 0.6379 | 0.8604 | **0.6858** | 0.1530 | 0.34 с |
| XGBoost *(base, `d=6, lr=0.1`)* | 0.7771 | 0.5641 | 0.7059 | 0.6271 | 0.8482 | 0.6617 | 0.1494 | 0.25 с |
| LightGBM (`n=200, leaves=31, balanced`) | 0.7658 | 0.5410 | 0.7754 | 0.6374 | 0.8607 | 0.6797 | 0.1495 | **0.14 с** |
| CatBoost (`iter=300, d=6, Balanced`) | 0.7637 | 0.5382 | 0.7727 | 0.6345 | 0.8583 | 0.6843 | 0.1507 | 0.85 с |
| **XGBoost (`Optuna`, 45 trials)** | 0.7566 | 0.5270 | **0.8102** | **0.6386** | **0.8620** | 0.6838 | 0.1562 | 1.72 с |
| **Calibrated XGB (`Isotonic`, cv=5)** *(бонус)* | **0.7984** | **0.6520** | 0.5160 | 0.5761 | **0.8620** | 0.6762 | **0.1296** | 2.48 с |

- **Лучшая модель по ранжированию и охвату (`best_model.pkl`):** `XGBoost (Optuna)` — 45 итераций `Optuna TPE` подняли 5-fold CV ROC-AUC с **0.8210** до **0.8447** (**+0.0237**), обеспечив на тесте **ROC-AUC = 0.8620**, максимальный **Recall = 0.8102** и лучший **F1 = 0.6386**.
- **Бонусная калибровка и бизнес-ROI (`calibrated_model.pkl`):** `CalibratedClassifierCV(method="isotonic", cv=5)` сохранила **ROC-AUC = 0.8620**, улучшила **Brier Score** с **0.1562** до **0.1296** и повысила **Accuracy = 0.7984**, **Precision = 0.6520**; настройка порога по чистой прибыли удержания (`LTV = 320 USD`, оффер `45 USD`, оптимум `τ = 0.13` против байесовского `0.14`) увеличила ожидаемую прибыль на тесте с **48 440 USD** до **76 835 USD** (**+58.6%**).
- **Интерпретация SHAP (`TreeExplainer`):** Топ-6 глобальных драйверов по `mean(|SHAP|)` — `Contract` (**0.6716**), `tenure` (**0.2669**), `MonthlyCharges` (**0.2287**), авторский **`HasFiberNoSecurity`** (**0.1883**), `TenureYears` (**0.1795**) и `TechSupport` (**0.1526**). Локальный разбор клиента максимального риска `5240-IJOQT` (`P = 94.34%`, факт `Churn = 1`) подтвердил ключевую роль помесячного контракта, стажа 1 месяц и незащищённой оптики.

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/8Rudolf8/ml-course-nikolaev/main/module-3-churn"

# Загрузка лучшей модели (XGBoost Optuna), калиброванной модели, кодировщиков и списка признаков
best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
calibrated_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/calibrated_model.pkl").content))
label_encoders = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/label_encoders.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-3-churn/
├── README.md                        # Описание и результаты Модуля 3
├── notebook.ipynb                   # Полный отчёт (14 разделов)
├── requirements.txt                 # Зависимости модуля
├── data/
│   ├── telco_churn.csv              # Исходный датасет (7 043 × 21)
│   └── churn_info.md                # Справочник по признакам датасета
├── models/
│   ├── best_model.pkl               # Лучшая модель — XGBoost (Optuna, 45 trials)
│   ├── rf_model.pkl                 # Random Forest (balanced)
│   ├── xgb_model.pkl                # XGBoost (base)
│   ├── lgbm_model.pkl               # LightGBM (balanced)
│   ├── cat_model.pkl                # CatBoost (Balanced)
│   ├── calibrated_model.pkl         # Calibrated XGBoost (Isotonic, бонус)
│   ├── scaler.pkl                   # StandardScaler (обучен на X_train)
│   ├── label_encoders.pkl           # Словарь LabelEncoder для 15 категорий
│   ├── feature_cols.json            # 26 признаков в строгом порядке
│   └── metrics.json                 # Метрики всех моделей, Optuna, ROI и SHAP
└── examples/
    ├── eda_plots.png                # Сетка 3x2 графиков EDA
    ├── feature_importance.png       # Важность Топ-10 признаков (сетка 2x2 для 4 ансамблей)
    ├── roc_curves.png               # ROC-кривые и Precision-Recall кривые всех 6 моделей
    ├── shap_summary.png             # SHAP Summary Plot (beeswarm)
    └── shap_waterfall.png           # SHAP Waterfall Plot для клиента 5240-IJOQT
```
