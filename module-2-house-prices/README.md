# 🏠 Module 2 — House Prices: Предобработка данных и регрессия

**Автор:** Николаев Рудольф Евгеньевич, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 15.12.26  
**Репозиторий:** [https://github.com/8Rudolf8/ml-course-nikolaev](https://github.com/8Rudolf8/ml-course-nikolaev)

---

## 🎯 Описание проекта

Полный регрессионный пайплайн на датасете **House Prices — Advanced Regression Techniques** (Ames Housing Dataset, 1 460 обучающих и 1 459 тестовых объектов, 79 исходных признаков, `RANDOM_STATE = 512`): аудит и доменная импутация пропусков (`MNAR` / `MAR` / `MCAR`), удаление двух аномальных выбросов, логарифмирование целевой переменной (`np.log1p`), конструирование 14 предметных признаков (включая 4 авторских относительных индекса `BsmtRatio`, `QualPerAge`, `PorchToLiving`, `RoomAvgSize`), порядковое и One-Hot кодирование (218 признаков), 5-fold кросс-валидация с диагностикой кривых обучения (`Learning Curves`), сравнение `OLS`, `Ridge`, `Lasso`, `ElasticNet` и двух бонусных моделей (**`CatBoostRegressor`** и **`StackingRegressor`** с мета-моделью `RidgeCV`), диагностика остатков с Q-Q plot, интерпретация весов и прикладная функция `predict_price()`.

## 📊 Результаты моделей (тестовая выборка, 20%)

| Модель | RMSE (log) | MAE (log) | R² (log) | RMSE ($) | MAE ($) | R² ($) |
|--------|------------|-----------|----------|----------|---------|--------|
| Linear Regression (OLS) | 0.1232 | 0.0876 | 0.8960 | \$22 648 | \$15 437 | 0.9160 |
| Ridge (`alpha=200.0`, GridSearchCV) | 0.1137 | 0.0828 | 0.9115 | \$22 061 | \$14 802 | 0.9203 |
| **Lasso (`alpha=0.003`, GridSearchCV)** | **0.1101** | **0.0820** | **0.9169** | **\$21 281** | **\$14 542** | **0.9258** |
| ElasticNet (`alpha=0.005`, `l1_ratio=0.6`) | 0.1101 | 0.0820 | 0.9170 | \$21 306 | \$14 550 | 0.9257 |
| CatBoost Regressor *(бонус)* | 0.1057 | 0.0741 | 0.9234 | \$22 773 | \$13 742 | 0.9151 |
| **Stacking (`Ridge+Lasso+ENet+CatBoost`)** *(бонус)* | **0.1056** | **0.0760** | **0.9237** | **\$21 109** | **\$13 687** | **0.9270** |

- **Лучшая линейная модель:** `Lasso` (**R² (log) = 0.9169**, **R² ($) = 0.9258**, **RMSE = \$21 281**, **MAE = \$14 542**), автоматически обнулила **126 из 218** признаков и оставила **92** наиболее значимых (авторский признак `RoomAvgSize` вошёл в **Топ-3** положительных коэффициентов).
- **Лучшая модель в целом:** `StackingRegressor` (**R² (log) = 0.9237**, **R² ($) = 0.9270**, **RMSE (log) = 0.1056**, **RMSE = \$21 109**, **MAE = \$13 687**), объединивший нелинейную точность `CatBoost` (в Топ-3 важности — авторский `QualPerAge`) с устойчивой экстраполяцией регуляризованных линейных моделей.

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/8Rudolf8/ml-course-nikolaev/main/module-2-house-prices"

# Загрузка лучшего ансамбля (Stacking), лучшей линейной модели (Lasso), scaler и списка признаков
best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
lasso_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lasso_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-2-house-prices/
├── README.md                    # Описание и результаты Модуля 2
├── notebook.ipynb               # Полный отчёт (14 разделов)
├── requirements.txt             # Зависимости модуля
├── data/
│   ├── train.csv                # Обучающая выборка (1460 × 81)
│   ├── test.csv                 # Тестовая выборка (1459 × 80)
│   └── house_prices_info.md     # Подробное описание датасета
├── models/
│   ├── best_model.pkl           # Лучшая модель (StackingRegressor)
│   ├── lr_model.pkl             # Linear Regression (OLS)
│   ├── ridge_model.pkl          # Ridge (GridSearchCV)
│   ├── lasso_model.pkl          # Lasso (GridSearchCV)
│   ├── enet_model.pkl           # ElasticNet (GridSearchCV)
│   ├── catboost_model.pkl       # CatBoost Regressor (бонус)
│   ├── scaler.pkl               # StandardScaler
│   ├── feature_cols.json        # 218 признаков в строгом порядке
│   └── metrics.json             # Метрики всех моделей
└── examples/
    ├── eda_plots.png            # Сетка 3x2 графиков EDA
    ├── predictions_scatter.png  # Реальные vs Предсказанные цены
    └── residuals.png            # Диагностика остатков и Q-Q plot
```
