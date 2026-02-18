import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import argparse

def generate_proba_column(dataset_path: str, output_path: str):
    """Genera la columna 'proba' y guarda el archivo enriquecido"""
    # Cargar el dataset
    df = pd.read_parquet(dataset_path)

    # Si no existe una columna de fecha, crear una ficticia usando el índice
    if 'date' not in df.columns:
        df['date'] = pd.date_range(start="2020-01-01", periods=len(df), freq='W')  # Asignamos fechas semanales

    # Eliminar las columnas de tipo datetime
    df = df.select_dtypes(exclude=['datetime64[ns]'])

    # Preprocesar los datos
    X = df.drop(columns=['stress_dd_7_4w', 'stress_dd_7_12w', 'L'], errors='ignore')  # Características
    y = df['stress_dd_7_12w']  # Objetivo

    # Rellenar los valores faltantes con la media de cada columna
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)  # Imputar los valores faltantes en X

    # Escalar las características
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # Entrenar el modelo de regresión logística
    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)

    # Generar las probabilidades de predicción (para la clase positiva)
    df['proba'] = model.predict_proba(X_scaled)[:, 1]  # Usamos la probabilidad de la clase 1

    # Guardar los resultados con la nueva columna 'proba'
    df.to_parquet(output_path, index=False)
    print(f"Archivo con la columna 'proba' guardado en {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generar la columna 'proba' para las predicciones de estrés.")
    parser.add_argument("--dataset", type=str, required=True, help="Ruta del dataset en formato Parquet.")
    parser.add_argument("--output", type=str, required=True, help="Ruta para guardar el archivo enriquecido con 'proba'.")

    args = parser.parse_args()
    generate_proba_column(args.dataset, args.output)
