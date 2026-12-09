
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 10)

np.random.seed(42)
n = 500
datos = pd.DataFrame({
    "area_m2": np.random.randint(50, 301, n),
    "habitaciones": np.random.randint(1, 6, n),
    "banos": np.random.randint(1, 4, n),
    "antiguedad": np.random.randint(0, 41, n),
    "distancia_centro_km": np.round(np.random.uniform(1, 30, n), 1),
    "garaje": np.random.randint(0, 2, n),
})
ruido = np.random.normal(0, 12, n)
datos["precio_millones"] = np.round(np.clip(
    35 + 0.45 * datos["area_m2"] + 6 * datos["habitaciones"]
    + 8 * datos["banos"] - 0.6 * datos["antiguedad"]
    - 1.8 * datos["distancia_centro_km"] + 10 * datos["garaje"] + ruido, 20, None), 2)
datos.to_csv("viviendas_simuladas.csv", index=False)
print(datos.head())
print(datos.describe().round(2))

X = datos.drop(columns="precio_millones")
y = datos["precio_millones"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

modelo = LinearRegression().fit(X_train, y_train)
bosque = RandomForestRegressor(n_estimators=200, random_state=42)
bosque.fit(X_train, y_train)

def evaluar(nombre, m):
    pred = m.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    cv = cross_val_score(m, X, y, cv=5, scoring="r2").mean()
    print(f"{nombre}: MAE={mae:.2f}  RMSE={rmse:.2f}  "
          f"R2={r2:.3f}  R2 CV(5)={cv:.3f}")
    return pred

pred = evaluar("Regresión lineal", modelo)
evaluar("Random Forest  ", bosque)

print("\nCoeficientes de la regresión lineal:")
for col, c in zip(X.columns, modelo.coef_):
    print(f"  {col:<20} {c:>7.2f}")
print(f"  {'intercepto':<20} {modelo.intercept_:>7.2f}")


nueva = pd.DataFrame([{"area_m2": 150, "habitaciones": 3, "banos": 2,
                       "antiguedad": 10, "distancia_centro_km": 8,
                       "garaje": 1}])
print(f"\nPrecio estimado: ₡{modelo.predict(nueva)[0]:.1f} millones")

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(y_test, pred, alpha=0.7, color="#1f4e9c")
lim = [y_test.min(), y_test.max()]
ax[0].plot(lim, lim, "r--", label="Predicción perfecta")
ax[0].set(title="Precio real vs. precio predicho",
          xlabel="Precio real (millones ₡)",
          ylabel="Precio predicho (millones ₡)")
ax[0].legend()
ax[1].hist(y_test - pred, bins=20, color="#1f4e9c", edgecolor="white")
ax[1].set(title="Distribución de los residuos",
          xlabel="Error (millones ₡)", ylabel="Frecuencia")
plt.tight_layout()
plt.savefig("grafica_resultados.png", dpi=150)
plt.show()
