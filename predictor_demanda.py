import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

def cargar_y_preprocesar_datos(ruta_archivo):
    """
    Carga los datos desde un archivo CSV y los preprocesa para el modelo.
    """
    # Cargar los datos
    df = pd.read_csv(ruta_archivo, parse_dates=['fecha'])

    # Crear características basadas en la fecha
    df['dia_semana'] = df['fecha'].dt.dayofweek
    df['mes'] = df['fecha'].dt.month
    df['anio'] = df['fecha'].dt.year
    df['dia_del_anio'] = df['fecha'].dt.dayofyear

    # Codificar 'producto_id'
    le = LabelEncoder()
    df['producto_id_encoded'] = le.fit_transform(df['producto_id'])

    # Guardar el mapeo para futuras predicciones
    mapeo_productos = dict(zip(le.classes_, le.transform(le.classes_)))
    mapeo_inverso = dict(zip(le.transform(le.classes_), le.classes_))


    return df, mapeo_productos, mapeo_inverso

def entrenar_modelo(df):
    """
    Entrena un modelo XGBoost con los datos proporcionados.
    """
    # Definir características (X) y el objetivo (y)
    features = ['dia_semana', 'mes', 'anio', 'dia_del_anio', 'producto_id_encoded']
    target = 'unidades_vendidas'

    X = df[features]
    y = df[target]

    # Dividir los datos en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Inicializar y entrenar el modelo
    modelo = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='rmse',
        early_stopping_rounds=50
    )

    print("\nEntrenando el modelo...")
    modelo.fit(X_train, y_train,
              eval_set=[(X_train, y_train), (X_test, y_test)],
              verbose=False)

    print("Modelo entrenado.")

    return modelo, X_test, y_test

def evaluar_modelo(modelo, X_test, y_test):
    """
    Evalúa el modelo con los datos de prueba y muestra el error.
    """
    predicciones = modelo.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predicciones))
    print(f"\nEvaluación del modelo - RMSE: {rmse:.2f}")
    return rmse

def predecir_demanda_futura(modelo, fecha_futura, producto_id, mapeo_productos):
    """
    Predice la demanda para una fecha y producto específicos.
    """
    # Crear un DataFrame con la fecha futura
    fecha = pd.to_datetime(fecha_futura)
    df_futuro = pd.DataFrame({'fecha': [fecha]})

    # Generar las mismas características que en el entrenamiento
    df_futuro['dia_semana'] = df_futuro['fecha'].dt.dayofweek
    df_futuro['mes'] = df_futuro['fecha'].dt.month
    df_futuro['anio'] = df_futuro['fecha'].dt.year
    df_futuro['dia_del_anio'] = df_futuro['fecha'].dt.dayofyear

    # Codificar el producto
    if producto_id not in mapeo_productos:
        raise ValueError(f"Producto '{producto_id}' no reconocido. Productos disponibles: {list(mapeo_productos.keys())}")

    df_futuro['producto_id_encoded'] = mapeo_productos[producto_id]

    # Seleccionar las características para la predicción
    features = ['dia_semana', 'mes', 'anio', 'dia_del_anio', 'producto_id_encoded']
    X_futuro = df_futuro[features]

    # Realizar la predicción
    prediccion = modelo.predict(X_futuro)

    return int(prediccion[0])

# --- Main execution ---
if __name__ == "__main__":
    # Cargar y preprocesar los datos
    datos, mapeo_prod, _ = cargar_y_preprocesar_datos('ventas.csv')

    print("Datos cargados y preprocesados:")
    print(datos.head())

    # Entrenar el modelo
    modelo_entrenado, X_prueba, y_prueba = entrenar_modelo(datos)

    # Evaluar el modelo
    evaluar_modelo(modelo_entrenado, X_prueba, y_prueba)

    # Ejemplo de predicción futura
    fecha_prediccion = '2024-03-15'
    producto_prediccion = 'PROD_B'
    demanda_estimada = predecir_demanda_futura(modelo_entrenado, fecha_prediccion, producto_prediccion, mapeo_prod)

    print(f"\n--- Predicción de Demanda ---")
    print(f"Producto: {producto_prediccion}")
    print(f"Fecha: {fecha_prediccion}")
    print(f"Demanda estimada: {demanda_estimada} unidades")