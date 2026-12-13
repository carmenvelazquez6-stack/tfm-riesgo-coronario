"""
Simulación de uso: calcula la probabilidad de enfermedad coronaria para un paciente nuevo con el
modelo final (regresión logística, 13 variables) que guarda analisis.py en modelo_final.joblib.
Herramienta académica: NO apta para uso clínico.

Uso: python3 predecir.py
"""
import joblib
import pandas as pd

m = joblib.load("modelo_final.joblib")
paciente = dict(edad=60, sexo_varon=1, tipo_dolor="asintomático", pas_reposo=140, colesterol=250, glucemia_120=0,
                ecg_reposo="normal", fc_max=140, angina_esfuerzo=1, depresion_st=1.5, pendiente_st="plana",
                n_vasos=1, talio="defecto reversible")
p = m["modelo"].predict_proba(pd.DataFrame([paciente])[m["columnas"]])[0, 1]
print(f"Probabilidad estimada de enfermedad coronaria: {100 * p:.1f} %")
