# Справочник по датасету Ames Housing / House Prices (Модуль 2)

**Источник:** Kaggle *House Prices — Advanced Regression Techniques* (реестр продаж недвижимости г. Эймс, штат Айова, США, 2006–2010 гг.).  
**Назначение:** задача регрессии — оценка итоговой стоимости сделки (`SalePrice`, USD).

## Файлы выборки
- `train.csv` — 1 460 объектов, 81 столбец (`Id`, 79 характеристик дома и `SalePrice`).
- `test.csv` — 1 459 объектов, 80 столбцов (без `SalePrice`).

## Основные группы характеристик
1. **Масштаб и планировка:** `GrLivArea` (жилая площадь), `TotalBsmtSF` (подвал), `1stFlrSF`, `2ndFlrSF`, `LotArea` (площадь участка), `TotRmsAbvGrd` (число комнат), `FullBath`, `HalfBath`.
2. **Качество и состояние:** `OverallQual` (интегральный балл качества 1–10), `OverallCond` (состояние 1–10), порядковые оценки отделки `ExterQual`, `KitchenQual`, `BsmtQual`, `GarageQual`, `HeatingQC` (`Po < Fa < TA < Gd < Ex`).
3. **Возраст и модернизация:** `YearBuilt` (год постройки), `YearRemodAdd` (год последнего ремонта), `YrSold` (год сделки), `GarageYrBlt`.
4. **Локация и окружение:** `Neighborhood` (25 жилых кварталов Эймса), `MSZoning`, `LotConfig`, `Condition1`.
5. **Дополнительные удобства:** гараж (`GarageType`, `GarageCars`, `GarageArea`), камины (`Fireplaces`, `FireplaceQu`), веранды и террасы (`WoodDeckSF`, `OpenPorchSF`, `ScreenPorch`), бассейн (`PoolArea`, `PoolQC`).

## Замечания по качеству данных
- В 17 столбцах значение `NA` является **структурным** и означает отсутствие элемента (нет бассейна, гаража, подвала или камина) — оно заменяется на `"None"` или `0`.
- `LotFrontage` (259 пропусков) заполняется районной медианой (`Neighborhood`).
- Целевая `SalePrice` имеет выраженную правую асимметрию (`Skewness = 1.88`) и переводится в логарифмическую шкалу `np.log1p(SalePrice)`.
- Две аномальные сделки (`GrLivArea > 4000` при `SalePrice < 300 000`) исключаются перед обучением.
