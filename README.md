# Caso práctico 3 – Predicción de precios de viviendas con Machine Learning

Proyecto del curso (Universidad Fidélitas) que aplica aprendizaje supervisado para
estimar el precio de una vivienda (en millones de colones) a partir de sus características.

## Contenido
- `prediccion_viviendas.py`: simulación de datos, entrenamiento, evaluación y gráficas.
- `viviendas_simuladas.csv`: 500 viviendas simuladas que genera el script.
- `grafica_resultados.png`: precio real vs. predicho y distribución de residuos.

## Modelos
- Regresión lineal múltiple (modelo principal)
- Random Forest (comparación)

## Resultados (datos de prueba, 100 viviendas)
| Métrica | Regresión lineal | Random Forest |
|---|---|---|
| MAE | 9.83 | 12.42 |
| RMSE | 12.47 | 15.68 |
| R² | 0.905 | 0.849 |
| R² validación cruzada (5) | 0.906 | 0.848 |

## Cómo ejecutarlo
```bash
pip install -r requirements.txt
python prediccion_viviendas.py
```

Autor: Carlos Andrés Hernández Mora
