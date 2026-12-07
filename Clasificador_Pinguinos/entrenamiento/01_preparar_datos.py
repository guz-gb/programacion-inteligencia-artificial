
import pandas as pd

ruta = "data/penguins_lter.csv"
df = pd.read_csv(ruta)

print("Datos Originales")
print("Número de registros:", len(df))
print("Número de columnas:", len(df.columns))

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
df = df.dropna()

print("Datos despues de la limpieza")
print("Registros restantes:", len(df))
print("Columnas utilizadas:", len(df.columns))

print("Especies de pinguinos")
print(df["Species"].value_counts())

print("Primeros registros")
print(df.head())

print("Valores Ausentes")
print(df.isnull().sum())
