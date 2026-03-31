[README.md](https://github.com/user-attachments/files/26365787/README.md)
# Machine Learning - Unidad 1
## Pipeline Reproducible: California Housing Dataset

**Curso:** Machine Learning - Escuela de Ingeniería, Universidad Mayor
**Dataset:** California Housing (Géron, 2022)
**Integrantes:** [Nombre 1] · [Nombre 2] · [Nombre 3]

---

## Objetivo

Predecir si una vivienda en California tiene un precio **sobre o bajo la mediana del mercado** (clasificación binaria: `house_category` = 1 cara, 0 barata), utilizando un pipeline reproducible de analítica de datos sobre el dataset *California Housing* (20,640 bloques residenciales, 10 variables).

---

## Pipeline del Proyecto

### 1. Selección de Framework

Se evaluaron tres frameworks para el problema:

| Framework | Decisión |
|-----------|----------|
| **Scikit-learn** | **Elegido.** Dataset mediano (~20k filas), clasificación binaria tabular, cubre todo el pipeline sin complejidad innecesaria. |
| TensorFlow / Keras | Descartado. Orientado a redes neuronales y deep learning, alta curva de aprendizaje y requiere GPU. |
| XGBoost / LightGBM | Descartado. Requiere ajuste cuidadoso de hiperparámetros y menor interpretabilidad. |

---

### 2. Calidad de Datos

#### 2.1 Exploración Inicial

- **Dimensiones:** 20,640 filas x 10 columnas
- **Variables numéricas (9):** `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`, `median_house_value`
- **Variables categóricas (1):** `ocean_proximity` (5 categorías: `<1H OCEAN` 44%, `INLAND` 32%, `NEAR OCEAN` 13%, `NEAR BAY` 11%, `ISLAND` <0.1%)
- **Hallazgo clave:** `median_house_value` presenta un techo artificial en $500,001 (dato censurado por el censo). Las variables `total_rooms`, `population` y `households` muestran asimetría fuerte (media >> mediana).

#### 2.2 Tratamiento de Outliers

**Método aplicado: Winsorización al percentil [1%, 99%]**

Se calculó el Coeficiente de Variación (CV) para cada variable. 7 de 9 variables presentaron CV > 15%, indicando alta dispersión:

| Variable | CV | Decisión |
|----------|-----|----------|
| `total_rooms` | 0.83 | Winsorizar |
| `population` | 0.79 | Winsorizar |
| `total_bedrooms` | 0.78 | Winsorizar |
| `households` | 0.77 | Winsorizar |
| `median_income` | 0.49 | Winsorizar |
| `median_house_value` | 0.56 | Winsorizar |
| `housing_median_age` | 0.44 | Winsorizar |
| `longitude` | 0.02 | OK |
| `latitude` | 0.06 | OK |

**Decisión:** Se eligió winsorización sobre eliminación porque los outliers representan viviendas reales con precios o características excepcionales, no errores de captura. Se recortaron los extremos sin eliminar registros, conservando los 20,640 datos (100%).

Ejemplo del efecto: `total_rooms` pasó de max 39,320 a 11,212; `population` de 35,682 a 5,805.

#### 2.3 Tratamiento de Missing Values

- **Variable afectada:** `total_bedrooms` con 207 nulos (1.0% del dataset)
- **Criterio del curso:**
  - < 15%: imputar con mediana (variable continua)
  - 15-30%: agregar columna dicotómica
  - > 30%: considerar eliminar la variable
- **Decisión:** Al estar bajo el umbral del 15%, se imputó con la mediana (435.0). No se crea variable dicotómica porque el dato faltante no tiene significado de negocio (un nulo no significa "sin dormitorios", solo dato no registrado).
- **Resultado:** 0 missing values restantes.

#### 2.4 Codificación de Variables Categóricas

- `ocean_proximity` se codificó mediante **One-Hot Encoding** (sin drop_first para mantener interpretabilidad de todas las categorías).
- Resultado: 4 columnas binarias nuevas (`ocean_proximity_<1H OCEAN`, `ocean_proximity_INLAND`, `ocean_proximity_NEAR BAY`, `ocean_proximity_NEAR OCEAN`).

#### 2.5 Creación de Variable Target

- Se binarizó `median_house_value` usando la mediana ($179,700) como corte:
  - `house_category = 0` (barata): 10,315 registros (50.0%)
  - `house_category = 1` (cara): 10,325 registros (50.0%)
- Clases perfectamente balanceadas.

---

### 3. Separación de Datos (Train / Validación / Test)

Se evaluaron tres métodos de split:

| Método | Ventaja | Desventaja | ¿Cuándo usar? |
|--------|---------|------------|----------------|
| Hold-out 70/30 | Simple, rápido | Dependiente de semilla | Exploración rápida |
| **Train/Val/Test 70/15/15** | **Permite ajustar hiperparámetros** | **Menos datos para entrenar** | **Clasificación general** |
| Split Temporal | Fiel a la realidad temporal | Requiere orden cronológico | Series de tiempo |

**Decisión:** Se utilizó el **método 70/15/15 con `stratify=y`**, que:

- Permite ajustar hiperparámetros en el conjunto de validación sin contaminar el test.
- Garantiza que la proporción de clases (~50/50) se mantiene idéntica en los tres conjuntos.
- Usa `random_state=42` para reproducibilidad.

| Conjunto | Registros | Proporción | Clase 1 |
|----------|-----------|------------|---------|
| Train | 14,456 | 70.0% | 50.0% |
| Validación | 3,088 | 15.0% | 50.0% |
| Test | 3,096 | 15.0% | 50.0% |

---

### 4. Análisis Discriminante de Variables

**Objetivo:** Evaluar qué variables aportan información para separar viviendas caras de baratas *antes* de entrenar cualquier modelo.

**Método:** t-test de dos muestras independientes (Welch's t-test) + Cohen's d.

**Hipótesis:**
- H₀: las medias de ambas clases son iguales
- H₁: las medias son distintas
- Significancia: p-value < 0.05

**Interpretación de Cohen's d:**
- |d| < 0.2 → efecto pequeño (variable poco útil)
- |d| 0.2-0.5 → efecto moderado
- |d| > 0.5 → efecto grande (buena discriminación)

**Resultados (ordenados por poder discriminante):**

| Variable | Media clase 0 | Media clase 1 | Diferencia | p-value | Cohen's d |
|----------|---------------|---------------|------------|---------|-----------|
| **`median_income`** | 2.881 | 4.822 | 1.941 | 0.000000 | **1.2767** |
| `total_rooms` | 2,328 | 2,848 | 519.5 | 0.000000 | 0.2827 |
| `latitude` | 35.923 | 35.333 | -0.591 | 0.000000 | -0.2808 |
| `households` | 461.7 | 523.0 | 61.3 | 0.000000 | 0.1829 |
| `housing_median_age` | 27.772 | 29.525 | 1.753 | 0.000000 | 0.1398 |
| `total_bedrooms` | 503.5 | 555.1 | 51.6 | 0.000000 | 0.1396 |
| `longitude` | -119.481 | -119.658 | -0.177 | 0.000000 | -0.0898 |
| `population` | 1,405.0 | 1,403.0 | -1.982 | 0.883632 | -0.0020 |

**Hallazgos principales:**
- `median_income` es la variable **más discriminante** con Cohen's d > 1.0 (efecto grande). El ingreso medio del vecindario es el factor que más diferencia viviendas caras de baratas.
- `population` **no es significativa** (p-value = 0.88), por lo que no aporta poder predictivo para este problema.
- 7 de 8 variables son estadísticamente significativas (p < 0.05), pero solo `median_income` tiene un efecto grande.

---

## Conclusión

1. **Framework:** Scikit-learn es el más adecuado para este problema por su simplicidad y potencia sobre datos tabulares medianos.

2. **Calidad de datos:** Se aplicó winsorización [1%, 99%] preservando los 20,640 registros. Solo `total_bedrooms` tenía missing values (1.0%), imputados con mediana. `ocean_proximity` se codificó con One-Hot Encoding.

3. **Split:** Método 70/15/15 con stratify, que mantiene proporciones de clase y permite ajustar hiperparámetros sin contaminar el test.

4. **Análisis discriminante:** `median_income` es la variable con mayor poder discriminante (Cohen's d = 1.28), mientras que `population` no aporta información significativa.

---

## Referencias

- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3a ed.). O'Reilly.
- Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning* (2a ed.). Springer.
- Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2a ed.). Erlbaum.
- Little, R. J. A. & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3a ed.). Wiley.
