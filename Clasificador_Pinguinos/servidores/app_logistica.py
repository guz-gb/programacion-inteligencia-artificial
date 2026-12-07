
from servidor_base import crear_servidor

app = crear_servidor("regresion_logistica")

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False
    )
