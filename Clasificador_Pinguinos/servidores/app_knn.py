
from servidor_base import crear_servidor

app = crear_servidor("knn")

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5004,
        debug=False
    )
