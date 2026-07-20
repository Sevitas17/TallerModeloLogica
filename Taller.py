import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

# 1. Configuración de renderizado para evitar errores de IDE
pio.renderers.default = "browser"

# 2. Generación de datos sintéticos (El "Dataset Externo")
# 50 casas con tamaños entre 50m2 y 250m2
np.random.seed(42)
tamaño_m2 = np.linspace(50, 250, 50)
# Simulamos un precio con un componente cuadrático + ruido aleatorio
precio_miles = 0.004 * tamaño_m2**2 - 0.2 * tamaño_m2 + 50 + np.random.normal(0, 8, 50)

# Guardamos en un DataFrame para trabajar profesionalmente
df = pd.DataFrame({'Tamaño': tamaño_m2, 'Precio': precio_miles})

# 1. Utiliza np.polyfit para ajustar un polinomio de grado 2 a los datos.
coeficientes=np.polyfit(df["Tamaño"],df["Precio"],2)
# 2. Crea una función (np.poly1d) con esos coeficientes.
modelo_polinomico=np.poly1d(coeficientes)
# 3. Genera una línea de predicción suave (x_pred, y_pred).
x_pred=np.linspace(min(df["Tamaño"]),max(df["Precio"]),100)
y_pred=modelo_polinomico(x_pred)
# 4. Grafica usando go.Scatter para los puntos y go.Scatter para la línea.
fig = go.Figure()
# Capa 1: Los datos reales (Dispersos)
fig.add_trace(go.Scatter(
    x=df["Tamaño"], y=df["Precio"], 
    mode='markers', 
    name='Datos Reales (Observaciones)',
    marker=dict(color='blue', size=8, opacity=0.6)
))

# Capa 2: El modelo matemático (Curva roja)
fig.add_trace(go.Scatter(
    x=x_pred, y=y_pred, 
    mode='lines', 
    name=f'Modelo: {modelo_polinomico}',
    line=dict(color='red', width=3)
))

# Ajustes estéticos
fig.update_layout(
    title="Análisis de Regresión: Ajuste del Modelo Polinómico",
    xaxis_title="Variable Independiente (Tamaño m2)",
    yaxis_title="Variable Dependiente (Precio)",
    template="plotly_white"
)

fig.show()