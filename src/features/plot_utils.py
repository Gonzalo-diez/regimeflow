import matplotlib.pyplot as plt

def plot_stress_trend(df):
    """Visualiza la tendencia de estrés del mercado a lo largo del tiempo"""
    df['semaphore'] = df['proba'].apply(lambda x: 'red' if x >= 0.67 else ('yellow' if x >= 0.4 else 'green'))
    
    # Graficar tendencia
    plt.figure(figsize=(10, 6))
    plt.plot(df['date'], df['proba'], label="Probabilidad de Estrés", color='blue')
    plt.scatter(df['date'], df['proba'], c=df['semaphore'].apply(lambda x: {'red': 'red', 'yellow': 'yellow', 'green': 'green'}[x]), label="Nivel de Estrés", alpha=0.6)
    plt.title("Tendencia de Estrés del Mercado")
    plt.xlabel("Fecha")
    plt.ylabel("Probabilidad de Estrés")
    plt.legend()
    plt.show()
