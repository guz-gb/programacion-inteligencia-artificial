# Clasificador de especies de pingüinos

## Descripción

Proyecto de Inteligencia Artificial que utiliza técnicas de Machine Learning para clasificar tres especies de pingüinos del archipiélago Palmer.

El proyecto utiliza cuatro algoritmos de clasificación:

- Regresión logística
- Support Vector Machine (SVM)
- Árboles de decisión
- K-Nearest Neighbors (KNN)

## Tecnologías utilizadas

- Python 3.14
- Conda
- Pandas
- NumPy
- Scikit-learn
- Flask
- Requests
- Joblib

## Estructura del proyecto

- `data/`: conjunto de datos original.
- `entrenamiento/`: scripts de preparación, transformación y entrenamiento.
- `modelos/`: modelos entrenados y objeto de preprocesamiento.
- `servidores/`: servicios web Flask para los cuatro modelos.
- `cliente/`: programa cliente que realiza las peticiones a los servidores.
- `environment.yml`: configuración del entorno Conda.

## Instalación y ejecución

### 1. Crear el entorno

Desde la carpeta raíz del proyecto:

```bash
conda env create -f environment.yml
```

### 2. Ejecutar los servidores

Abrir cuatro terminales independientes y ejecutar un servidor en cada una:

```bash
conda run -n pinguinos314 python servidores/app_logistica.py
```

```bash
conda run -n pinguinos314 python servidores/app_svm.py
```

```bash
conda run -n pinguinos314 python servidores/app_arbol.py
```

```bash
conda run -n pinguinos314 python servidores/app_knn.py
```

### 3. Ejecutar el cliente

Con los cuatro servidores activos, abrir otra terminal y ejecutar:

```bash
conda run -n pinguinos314 python cliente/cliente.py
```

El cliente realiza dos peticiones a cada modelo, ocho peticiones en total.

## Resultados

Se han entrenado y evaluado cuatro modelos de clasificación.

Los modelos se han serializado utilizando Joblib y se han desplegado mediante cuatro servicios web Flask independientes.

Se han realizado ocho peticiones de prueba, dos por cada modelo. Los cuatro clasificadores han devuelto los mismos resultados para los dos ejemplares utilizados en las pruebas:

- Pingüino 1: Gentoo penguin (*Pygoscelis papua*).
- Pingüino 2: Chinstrap penguin (*Pygoscelis antarctica*).

Todas las peticiones finalizaron correctamente.