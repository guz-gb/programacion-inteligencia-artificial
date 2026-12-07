
from flask import Flask, request, jsonify
import joblib
import numpy as np
import os


def crear_servidor(nombre_modelo):

    app = Flask(__name__)

    ruta_modelo = os.path.join(
        "modelos",
        nombre_modelo + ".joblib"
    )

    ruta_preprocesamiento = os.path.join(
        "modelos",
        "preprocesamiento.joblib"
    )

    modelo = joblib.load(ruta_modelo)

    preprocesamiento = joblib.load(
        ruta_preprocesamiento
    )

    vectorizador = preprocesamiento["vectorizador"]
    escalador = preprocesamiento["escalador"]

    columnas_numericas = preprocesamiento[
        "columnas_numericas"
    ]

    especies = preprocesamiento["especies"]

    especies_inversas = {
        numero: especie
        for especie, numero in especies.items()
    }

    @app.route("/", methods=["GET"])
    def inicio():

        return jsonify({
            "mensaje": "Servidor de clasificacion de pinguinos",
            "modelo": nombre_modelo,
            "estado": "activo"
        })

    @app.route("/health", methods=["GET"])
    def estado():

        return jsonify({
            "modelo": nombre_modelo,
            "estado": "funcionando"
        })

    @app.route("/predict", methods=["POST"])
    def predecir():

        try:

            datos = request.get_json(silent=True)

            if not isinstance(datos, dict):
                return jsonify({
                    "error": "Se requiere un objeto JSON"
                }), 400

            campos = [
                "Island",
                "Sex",
                "Culmen Length (mm)",
                "Culmen Depth (mm)",
                "Flipper Length (mm)",
                "Body Mass (g)"
            ]

            faltantes = [
                campo for campo in campos
                if campo not in datos
            ]

            if faltantes:
                return jsonify({
                    "error": "Faltan campos obligatorios",
                    "campos_faltantes": faltantes
                }), 400

            island = datos["Island"]
            sex = datos["Sex"]

            if not isinstance(island, str) or not isinstance(sex, str):
                return jsonify({
                    "error": "Island y Sex deben ser textos"
                }), 400

            try:
                valores_numericos = [
                    float(datos[columna])
                    for columna in columnas_numericas
                ]

                if not np.all(np.isfinite(valores_numericos)):
                    raise ValueError()

            except (TypeError, ValueError):
                return jsonify({
                    "error": "Las variables numericas deben ser numeros validos"
                }), 400

            datos_categoricos = {
                "Island": island,
                "Sex": sex
            }

            datos_categoricos = vectorizador.transform([
                datos_categoricos
            ])

            datos_numericos = escalador.transform([
                valores_numericos
            ])

            entrada = np.hstack([
                datos_categoricos,
                datos_numericos
            ])

            prediccion = modelo.predict(entrada)[0]

            especie = especies_inversas[int(prediccion)]

            return jsonify({
                "modelo": nombre_modelo,
                "prediccion": especie,
                "codigo_especie": int(prediccion),
                "estado": "correcto"
            })

        except Exception as error:

            return jsonify({
                "error": "No se pudo realizar la prediccion",
                "detalle": str(error)
            }), 500

    return app
