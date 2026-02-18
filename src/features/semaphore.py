import matplotlib.pyplot as plt

def generate_semaphore_signal(proba, threshold=0.67):
    """Genera la señal de semáforo en función de la probabilidad y el umbral"""
    if proba >= threshold:
        return 'Alto Estrés'  # Rojo
    elif proba >= 0.4:
        return 'Estrés Moderado'  # Amarillo
    else:
        return 'Bajo Estrés'  # Verde

def plot_stress_semaphore(proba, threshold=0.67):
    """Muestra un semáforo de estrés visual"""
    if proba >= threshold:
        color = 'red'  # Rojo
        status = 'Alto Estrés'
    elif proba >= 0.4:
        color = 'yellow'  # Amarillo
        status = 'Estrés Moderado'
    else:
        color = 'green'  # Verde
        status = 'Bajo Estrés'

    fig, ax = plt.subplots(figsize=(2, 2))
    ax.set_facecolor(color)
    ax.text(0.5, 0.5, f'{status}\n{proba:.2f}', fontsize=14, ha='center', va='center', color='white')
    ax.set_xticks([]); ax.set_yticks([])  # Eliminar ejes
    plt.show()