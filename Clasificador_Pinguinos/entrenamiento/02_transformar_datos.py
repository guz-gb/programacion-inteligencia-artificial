
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler

ruta = "data/penguins_lter.csv"
df = pd.read_csv(ruta)

columnas = [
    "Species",
    "Island",
    "Culmen Length (mm)",
    "Culmen Depth (mm)",
    "Flipper Length (mm)",
    "Body Mass (g)",
    "Sex"
]

df = df[columnas].copy()
df = df.replace(".", pd.NA)

columnas_numericas = [
    "Culmen Length (mm)",
    "Culmen Depth (mm)",
    "Flipper Length (mm)",
    "Body Mass (g)"
]

for columna in columnas_numericas:
    df[columna] = pd.to_numeric(
        df[columna], errors="coerce"
    )

df = df.dropna()

print("Registros disponibles:", len(df))

X = df.drop(columns=["Species"])
y = df["Species"]

especies = sorted(y.unique())

species_mapping = {
    especie: numero
    for numero, especie in enumerate(especies)
}

y = y.map(species_mapping)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Division de los datos")
print("Entrenamiento:", len(X_train))
print("Prueba:", len(X_test))


columnas_categoricas = ["Island", "Sex"]

X_train_cat = X_train[columnas_categoricas].to_dict(orient="records")
X_test_cat = X_test[columnas_categoricas].to_dict(orient="records")

vectorizador = DictVectorizer(sparse=False)

X_train_cat_encoded = vectorizador.fit_transform(X_train_cat)
X_test_cat_encoded = vectorizador.transform(X_test_cat)


X_train_num = X_train[columnas_numericas].values
X_test_num = X_test[columnas_numericas].values

escalador = StandardScaler()

X_train_num_scaled = escalador.fit_transform(X_train_num)
X_test_num_scaled = escalador.transform(X_test_num)


X_train_final = np.hstack([
    X_train_cat_encoded,
    X_train_num_scaled
])

X_test_final = np.hstack([
    X_test_cat_encoded,
    X_test_num_scaled
])


print("\n Resultado de la transformacion")

print("Forma X_train:", X_train_final.shape)
print("Forma X_test:", X_test_final.shape)

print("\nVariables generadas:")
print(vectorizador.get_feature_names_out())

print("\nMedia de las variables numericas de entrenamiento:")
print(escalador.mean_)

print("\nDesviacion tipica:")
print(escalador.scale_)


datos_preparados = {
    "X_train": X_train_final,
    "X_test": X_test_final,
    "y_train": y_train.to_numpy(),
    "y_test": y_test.to_numpy(),
    "especies": species_mapping,
    "columnas_numericas": columnas_numericas,
    "columnas_categoricas": columnas_categoricas
}

joblib.dump(datos_preparados,"entrenamiento/datos_preparados.joblib")

preprocesamiento = {
    "vectorizador": vectorizador,
    "escalador": escalador,
    "columnas_numericas": columnas_numericas,
    "columnas_categoricas": columnas_categoricas,
    "especies": species_mapping
}

joblib.dump(preprocesamiento,"modelos/preprocesamiento.joblib")

print("\nArchivos guardados correctamente.")
print("Proceso de preparacion finalizado.")
