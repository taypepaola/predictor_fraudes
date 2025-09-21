from flask import Flask, render_template, request # type: ignore
import joblib # type: ignore
import numpy as np # type: ignore

app = Flask(__name__)

# Cargar modelo con manejo de errores
try:
    modelo = joblib.load("modelo_prestamo.pkl")
except FileNotFoundError:
    raise RuntimeError("No se encontró 'modelo_prestamo.pkl'. Colócalo en la carpeta del proyecto.")
except Exception as e:
    raise RuntimeError(f"Error al cargar el modelo: {e}")

map_historial = {"Bueno": 2, "Regular": 1, "Malo": 0}

@app.route("/")
def home():
    return render_template("index.html", active_page="inicio")

@app.route("/prestamo", methods=["GET", "POST"])
def prestamo():
    resultado, error = None, None
    if request.method == "POST":
        try:
            edad = int(request.form.get("edad","").strip())
            ingreso = int(request.form.get("ingreso","").strip())
            monto = int(request.form.get("monto","").strip())
            plazo = int(request.form.get("plazo","").strip())
            historial = request.form.get("historial","").strip().title()
            gastos = int(request.form.get("gastos","").strip())
            trabajo = request.form.get("trabajo","").strip().lower()
            interes = float(request.form.get("interes","").strip())  # % anual o mensual según tu UI

            # Validaciones
            if not (18 <= edad <= 70): raise ValueError("Edad fuera de rango (18–70).")
            if not (1000 <= ingreso <= 8000): raise ValueError("Ingreso fuera de rango (1000–8000).")
            if not (500 <= monto <= 50000): raise ValueError("Monto fuera de rango (500–50000).")
            if plazo not in [12, 24, 36, 48, 60]: raise ValueError("Plazo inválido (12/24/36/48/60).")
            if historial not in map_historial: raise ValueError("Historial inválido (Bueno/Regular/Malo).")
            if not (500 <= gastos <= 3000): raise ValueError("Gastos fuera de rango (500–3000).")
            if trabajo not in ["sí", "si", "no"]: raise ValueError("Trabajo debe ser Sí/No.")
            if not (1.0 <= interes <= 20.0): raise ValueError("Interés fuera de rango (1–20).")

            historial_num = map_historial[historial]
            trabajo_num = 1 if trabajo in ["sí","si"] else 0

            # Si tu interés es ANUAL, descomenta la conversión a mensual:
            # interes_mensual = (interes/100) / 12
            # Si el interés ya es mensual, usa esto:
            interes_mensual = interes/100

            monto_total = monto * (1 + interes_mensual) ** plazo
            cuota_mensual = monto_total / plazo
            dinero_sobrante = ingreso - gastos - cuota_mensual

            datos_cliente = np.array([[
                edad, ingreso, monto, plazo, historial_num, gastos, trabajo_num,
                dinero_sobrante, interes_mensual
            ]])

            pred = modelo.predict(datos_cliente)[0]
            probas = modelo.predict_proba(datos_cliente)[0]
            idx = list(modelo.classes_).index(pred)
            prob = probas[idx]

            resultado = {
                "estado": "Pagado" if pred == 1 else "Incumplido",
                "confianza": round(prob * 100, 2),
                "cuota_mensual": round(cuota_mensual, 2),
                "dinero_sobrante": round(dinero_sobrante, 2),
                "monto_total": round(monto_total, 2),
            }

        except ValueError as e:
            error = f"Entrada inválida: {e}"
        except Exception as e:
            error = f"Ocurrió un error inesperado: {e}"

    return render_template("prestamo.html", resultado=resultado, error=error, active_page="prestamo")
if __name__ == "__main__":
    app.run(debug=True)

