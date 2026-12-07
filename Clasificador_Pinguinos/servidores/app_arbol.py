
from servidor_base import crear_servidor

app = crear_servidor("arbol_decision")

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5003,
        debug=False
    )
