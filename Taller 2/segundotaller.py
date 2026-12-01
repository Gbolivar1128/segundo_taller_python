import time
from pathlib import Path
import numpy as np
import matplotlib.image as mpimg

# Iniciar el cronómetro
inicio = time.perf_counter()

# 1. Cargar la imagen usando ruta relativa segura
carpeta_actual = Path(__file__).resolve().parent
ruta_imagen = carpeta_actual / 'data' / 'cria-leopardo-nieves.png'
ruta_salida = carpeta_actual / 'data' / 'cria-leopardo-nieves-azul.png'

imagen = mpimg.imread(ruta_imagen)

# Asegurar formato entero (0-255) y descartar canal alfa si existe
if imagen.dtype != np.uint8:
    imagen_rgb = (imagen[:, :, :3] * 255).astype(np.uint8)
else:
    imagen_rgb = imagen[:, :, :3]

# 2. Aplanar píxeles y contar frecuencias solo con NumPy
pixeles = imagen_rgb.reshape(-1, 3)
colores_unicos, conteos = np.unique(pixeles, axis=0, return_counts=True)

# Ordenar de mayor a menor frecuencia para obtener el Top 10
indices_ordenados = np.argsort(-conteos)
top_10_colores = colores_unicos[indices_ordenados[:10]]
top_10_conteos = conteos[indices_ordenados[:10]]

# Punto 1: Mostrar el color RGB más frecuente
color_top_1 = tuple(int(c) for c in top_10_colores[0])
print(f"1. Color RGB más frecuente: {color_top_1} (aparece {top_10_conteos[0]} veces)")

# 3. Punto 2: Reemplazar los 10 colores más frecuentes por azul (0, 0, 255)
imagen_modificada = imagen_rgb.copy()
azul_puro = np.array([0, 0, 255], dtype=np.uint8)

for color in top_10_colores:
    mascara = np.all(imagen_rgb == color, axis=-1)
    imagen_modificada[mascara] = azul_puro

# Guardar la imagen resultante
mpimg.imsave(ruta_salida, imagen_modificada)

# Detener cronómetro y mostrar tiempo total
fin = time.perf_counter()
print(f"2. Imagen guardada con el Top 10 reemplazado por azul en: {ruta_salida.name}")
print(f"⏱️ Tiempo total de ejecución: {fin - inicio:.4f} segundos")

### Explicación de las funciones de NumPy


import numpy as np

# 1. Cargar los valores numéricos desde data/cierres.csv
# Nota: Si tu archivo CSV no tiene fila de encabezados, cambia skiprows=1 por skiprows=0
from pathlib import Path
import numpy as np

# Usar la ruta exacta de la carpeta donde está segundotaller.py
carpeta_actual = Path(__file__).resolve().parent
ruta_cierres = carpeta_actual / 'data' / 'cierres.csv'
ruta_salida = carpeta_actual / 'data' / 'cierre_aceptable.csv'

cierres = np.loadtxt(ruta_cierres, delimiter=',', skiprows=1)


print("Primeros 5 valores originales:", cierres[:5])

# 2. Recortar los valores fuera del rango [95.0, 105.0]
cierres_recortados = np.clip(cierres, 95.0, 105.0)

# 3. Redondear a céntimos (2 decimales) utilizando np.rint
cierres_aceptables = np.rint(cierres_recortados * 100) / 100

print("Primeros 5 valores procesados:", cierres_aceptables[:5])

# 4. Guardar el resultado en data/cierre_aceptable.csv con formato de 2 decimales
from pathlib import Path

# Guarda el archivo en la misma carpeta donde está el CSV original
ruta_salida = Path(ruta_cierres).parent / 'cierre_aceptable.csv'
np.savetxt(ruta_salida, cierres_aceptables, delimiter=',', fmt='%.2f')
print("✅ Archivo 'data/cierre_aceptable.csv' generado con éxito.")

import numpy as np
from tqdm import tqdm

def multiplicar_matrices_aleatorias():
    # 1. Definir la cantidad y tamaño de las matrices cuadradas
    cantidad_matrices = 100
    dimension = 100  # Matrices de 100x100 para que la última dimensión de A coincida con la penúltima de B

    # 2. Generar las 100 matrices aleatorias con valores entre 0 y 1
    matrices = [np.random.rand(dimension, dimension) for _ in range(cantidad_matrices)]

    resultados = []
    
    # Total de pares únicos (i < j): 100 * 99 / 2 = 4950
    total_operaciones = (cantidad_matrices * (cantidad_matrices - 1)) // 2

    # 3. Multiplicar cada matriz i con todas las posteriores j usando numpy.dot
    with tqdm(total=total_operaciones, desc="Multiplicando matrices", unit="op") as barra:
        for i in range(cantidad_matrices):
            for j in range(i + 1, cantidad_matrices):
                producto = np.dot(matrices[i], matrices[j])
                resultados.append(producto)
                barra.update(1)

    print(f"\n✅ Proceso finalizado.")
    print(f"Total de multiplicaciones realizadas: {len(resultados)}")
    print(f"Forma de cada matriz resultante: {resultados[0].shape}")

if __name__ == "__main__":
    multiplicar_matrices_aleatorias()
