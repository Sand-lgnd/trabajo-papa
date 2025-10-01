import pandas as pd
import numpy as np

# Create a date range for two years
dates = pd.to_datetime(pd.date_range(start='2022-01-01', end='2023-12-31', freq='D'))

# Create a list of products
products = ['PROD_A', 'PROD_B', 'PROD_C', 'PROD_D', 'PROD_E']

# Create a dataframe to store the data
data = []

# Generate data for each product
for product in products:
    # Generate a base sales number for each day
    sales = np.random.randint(50, 200, size=len(dates))

    # Create a dataframe for the product
    df = pd.DataFrame({'fecha': dates, 'producto_id': product, 'unidades_vendidas': sales})

    # Add seasonality (e.g., higher sales in December)
    df.loc[df['fecha'].dt.month == 12, 'unidades_vendidas'] *= 1.5

    # Add weekend effect (e.g., higher sales on weekends)
    df.loc[df['fecha'].dt.dayofweek >= 5, 'unidades_vendidas'] *= 1.2

    # Add some random noise
    df['unidades_vendidas'] += np.random.randint(-10, 10, size=len(dates))

    # Make sure sales are not negative
    df['unidades_vendidas'] = df['unidades_vendidas'].clip(lower=0)

    # Append to the list
    data.append(df)

# Concatenate all dataframes
final_df = pd.concat(data)

# Save to CSV
final_df.to_csv('ventas.csv', index=False)

print("Datos de muestra generados y guardados en 'ventas.csv'")