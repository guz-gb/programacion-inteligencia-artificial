
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

datos = joblib.load(
    "entrenamiento/datos_preparados.joblib"
)

X_train = datos["X_train"]
X_test = datos["X_test"]

y_train = datos["y_train"]
y_test = datos["y_test"]

especies = datos["especies"]

nombres_especies = [
    especie for especie, numero
    in sorted(especies.items(), key=lambda x: x[1])
]

print("Datos cargados correctamente")
print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)


modelos = {

    "regresion_logistica": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "svm": SVC(
        kernel="rbf",
        C=1.0,
        random_state=42
    ),

    "arbol_decision": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "knn": KNeighborsClassifier(
        n_neighbors=5
    )
}


os.makedirs("modelos", exist_ok=True)

resultados = {}


for nombre, modelo in modelos.items():

    print("ENTRENANDO:", nombre.upper())

    modelo.fit(X_train, y_train)

    predicciones = modelo.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predicciones
    )

    resultados[nombre] = accuracy

    print("\nExactitud del modelo:")
    print(f"{accuracy * 100:.2f}%")

    print("\nInforme de clasificación:")
    print(
        classification_report(
            y_test,
            predicciones,
            labels=[0, 1, 2],
            target_names=nombres_especies,
            zero_division=0
        )
    )

    print("Matriz de confusión:")
    print(
        confusion_matrix(
            y_test,
            predicciones,
            labels=[0, 1, 2]
        )
    )

    ruta_modelo = f"modelos/{nombre}.joblib"

    joblib.dump(modelo, ruta_modelo)

    print("\nModelo guardado en:", ruta_modelo)


print("\nComparacion final de modelos")

for nombre, accuracy in resultados.items():

    print(f"{nombre}: {accuracy * 100:.2f}%")

mejor_modelo = max(
    resultados,
    key=resultados.get
)

print("\nMejor modelo:", mejor_modelo)
print("Exactitud:",f"{resultados[mejor_modelo] * 100:.2f}%")

print("\nTODOS LOS MODELOS HAN SIDO ENTRENADOS")
