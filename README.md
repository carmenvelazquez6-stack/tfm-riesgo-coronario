# Regresión logística frente a random forest para clasificar enfermedad coronaria (UCI Heart Disease, Cleveland)

Código, datos y resultados del Trabajo Fin de Máster *Clasificación del riesgo de enfermedad coronaria mediante aprendizaje automático: regresión logística frente a random forest y valor añadido de las pruebas diagnósticas sobre los factores de riesgo clásicos* (Máster Universitario en Aplicaciones de la Inteligencia Artificial en Sanidad).

Todas las cifras, tablas y figuras de la memoria se generan ejecutando `analisis.py` sobre el fichero de `datos/`.

## Datos

- **Conjunto:** UCI Heart Disease, subconjunto Cleveland (303 pacientes, 14 atributos).
- **Fuente original:** Janosi, A., Steinbrunn, W., Pfisterer, M. y Detrano, R. (1989). *Heart Disease* [Conjunto de datos]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/45/heart+disease · https://doi.org/10.24432/C52P4X
- **Licencia:** Creative Commons Attribution 4.0 (CC BY 4.0).
- **Fichero usado:** `datos/heart.csv`, el fichero facilitado por el máster (303 pacientes, 14 columnas, sin valores faltantes). El desenlace `num` (0-4) se dicotomiza en el código: 0 = sin enfermedad y 1-4 = estenosis > 50 % en al menos un vaso.
- **Comparación con el original:** `datos/processed.cleveland.data` es el fichero oficial de UCI (descripción en `datos/heart-disease.names`). heart.csv coincide con él celda a celda salvo en 6 valores que en UCI faltan (`?`) y en heart.csv vienen rellenos con el valor más frecuente: `ca` = 0 en 4 pacientes y `thal` = 3 (normal) en 2. El fichero UCI solo se usa para localizar esos 6 pacientes en el análisis de sensibilidad.

## Estructura

```
analisis.py          # análisis completo (EDA, modelos, validación, optimización, figuras)
predecir.py          # simulación de uso: carga el modelo final y estima el riesgo de un paciente
modelo_final.joblib  # regresión logística final entrenada con las 13 variables
requirements.txt     # versiones de las librerías utilizadas
datos/               # heart.csv (datos del análisis) y el fichero original de UCI con su descripción
resultados/          # tablas de salida (CSV/JSON)
figuras/             # figuras de la memoria (PNG): 3 del análisis exploratorio y 5 de resultados
```

## Cómo reproducirlo

```bash
python3 -m venv venv && source venv/bin/activate      # opcional
pip install -r requirements.txt
python3 analisis.py
python3 predecir.py     # ejemplo de uso del modelo final (solo con fines académicos)
```

Tarda unos 10-15 minutos (la validación cruzada anidada es la parte más lenta). La semilla está fijada (2025), así que los resultados de `resultados/` y `figuras/` se regeneran idénticos.

## Diseño del análisis

- **Modelos:** regresión logística (L2, C = 1) y random forest (500 árboles, min_samples_leaf = 5).
- **Conjuntos de variables:** el *clásico* tiene 5 variables (edad, sexo, PAS, colesterol y glucemia > 120). El *completo* tiene las 13.
- **Validación:** validación cruzada estratificada de 5 particiones repetida 20 veces. El preprocesamiento va dentro de un `Pipeline` para que no haya fuga de información.
- **Métricas:** AUC-ROC, exactitud, sensibilidad, especificidad (umbral 0,5), Brier, y pendiente e intercepto de calibración.
- **Comparación:** prueba t corregida para remuestreo (Nadeau y Bengio, 2003).
- **Interpretabilidad:** odds ratios (statsmodels) e importancia por permutación del random forest.
- **Sensibilidad:** exclusión de los 6 pacientes con valores rellenados y ajuste de hiperparámetros con validación cruzada anidada.
- **Análisis exploratorio:** distribuciones, porcentaje de enfermedad por categoría y correlaciones de Spearman.
- **Optimización:** búsqueda de hiperparámetros y elección del umbral de decisión (índice de Youden).
- **Simulación de uso:** el modelo final se guarda y se aplica a tres pacientes ficticios.

## Resultados principales

| Modelo | Variables | AUC media (DE) | Sensibilidad | Especificidad | Brier | Pendiente de calibración |
|---|---|---|---|---|---|---|
| Regresión logística | Clásico (5 var.) | 0.705 (0.059) | 0.598 | 0.684 | 0.218 | 0.91 |
| Random forest | Clásico (5 var.) | 0.710 (0.060) | 0.590 | 0.699 | 0.215 | 0.90 |
| Regresión logística | Completo (13 var.) | 0.911 (0.039) | 0.786 | 0.891 | 0.118 | 0.94 |
| Random forest | Completo (13 var.) | 0.904 (0.038) | 0.777 | 0.856 | 0.133 | 1.66 |

## Ficheros de resultados

| Fichero | Contenido |
|---|---|
| `tabla1_descriptiva.csv` | Características de la muestra según el desenlace |
| `metricas_por_particion.csv` | Métricas de cada una de las 100 particiones por modelo |
| `resumen_modelos.csv` | Resumen de rendimiento y calibración (Tabla 3) |
| `comparaciones.json` | Comparaciones pareadas de AUC (Tabla 4) |
| `odds_ratios_completo.csv` | Odds ratios del modelo logístico completo (Figura 7) |
| `importancia_rf.csv` | Importancia por permutación (Figura 8) |
| `sensibilidad.json` | Análisis de sensibilidad |
| `matrices_confusion.json` | Matrices de confusión (umbral 0,5) |
| `correlaciones_spearman.csv` | Correlaciones del análisis exploratorio |
| `umbrales_rl_completo.csv` | Sensibilidad y especificidad según el umbral (incluye Youden) |
| `hiperparametros_optimos.json` | Hiperparámetros elegidos en la validación anidada |
| `simulacion_pacientes_ficticios.csv` | Probabilidades estimadas para los pacientes ficticios |
| `meta.json` | Tamaño muestral, faltantes, semilla y versiones |

## Uso de inteligencia artificial

El código de este repositorio se escribió con la ayuda de un asistente de IA generativa (Claude, de Anthropic). Así se declara en la nota de transparencia de la memoria del TFM.
