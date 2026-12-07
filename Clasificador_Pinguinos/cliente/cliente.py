
import requests

servidores = {
    "Regresion logistica": "http://127.0.0.1:5001/predict",
    "SVM": "http://127.0.0.1:5002/predict",
    "Arbol de decision": "http://127.0.0.1:5003/predict",
    "KNN": "http://127.0.0.1:5004/predict"
}

pinguinos = [

    {
        "nombre": "Pinguino 1",
        "Island": "Biscoe",
        "Sex": "MALE",
        "Culmen Length (mm)": 45.2,
        "Culmen Depth (mm)": 14.8,
        "Flipper Length (mm)": 212,
        "Body Mass (g)": 5200
    },
    {
        "nombre": "Pinguino 2",
        "Island": "Dream",
        "Sex": "FEMALE",
        "Culmen Length (mm)": 46.5,
        "Culmen Depth (mm)": 17.9,
        "Flipper Length (mm)": 192,
        "Body Mass (g)": 3500
    }
]

def realizar_prediccion(nombre_modelo, url, pinguino):


    print("\n MODELO:", nombre_modelo)
    print("EJEMPLAR:", pinguino["nombre"])

    datos = {
        clave: valor
        for clave, valor in pinguino.items()
        if clave != "nombre"
    }

    try:

        respuesta = requests.post(
            url,
            json=datos,
            timeout=10
        )

        respuesta.raise_for_status()

        resultado = respuesta.json()

        print("Estado:", resultado["estado"])
        print("Especie predicha:", resultado["prediccion"])
        print("Codigo:", resultado["codigo_especie"])

    except requests.exceptions.RequestException as error:

        print("Error de comunicacion:", error)

    except (ValueError, KeyError) as error:

        print("Error al procesar la respuesta:", error)

print("CLASIFICADOR DE PINGUINOS")

contador = 0

for nombre_modelo, url in servidores.items():

    for pinguino in pinguinos:

        realizar_prediccion(
            nombre_modelo,
            url,
            pinguino
        )

        contador += 1

print("\n PROCESO FINALIZADO")
print("Total de peticiones realizadas:", contador)
