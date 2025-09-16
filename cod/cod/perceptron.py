from dataclasses import dataclass
import json
import numpy as np
import cv2
import serial
import time
import os
from datetime import datetime
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
# Configuración de la cámara
CAMERA_IP = "192.168.1.18"  # Cambia esta IP por la de tu cámara
CAMERA_PORT = "8080"

def get_camera_url():
    """Retorna la URL de la cámara usando la configuración actual"""
    return f"http://{CAMERA_IP}:{CAMERA_PORT}/video"

def cambiar_ip_camara():
    """Permite cambiar la IP de la cámara"""
    global CAMERA_IP, CAMERA_PORT
    
    print("=== CAMBIAR IP DE CÁMARA ===")
    print(f"IP actual: {CAMERA_IP}")
    print(f"Puerto actual: {CAMERA_PORT}")
    
    nueva_ip = input(f"\nIngresa la nueva IP (presiona Enter para mantener {CAMERA_IP}): ").strip()
    if nueva_ip:
        CAMERA_IP = nueva_ip
        print(f"✓ IP cambiada a: {CAMERA_IP}")
    
    nuevo_puerto = input(f"Ingresa el nuevo puerto (presiona Enter para mantener {CAMERA_PORT}): ").strip()
    if nuevo_puerto:
        CAMERA_PORT = nuevo_puerto
        print(f"✓ Puerto cambiado a: {CAMERA_PORT}")
    
    print(f"\nURL de cámara actualizada: {get_camera_url()}")
    print("Los cambios se aplicarán en la próxima conexión a la cámara.")

@dataclass
class OVRPerceptron:
    n_classes: int
    n_features: int
    lr: float = 0.1

    def __post_init__(self):
        self.W = np.zeros((self.n_classes, self.n_features), dtype=np.float32)
        self.b = np.zeros((self.n_classes,), dtype=np.float32)

    def sigmoid(self, x):
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x):
        s = self.sigmoid(x)
        return s * (1 - s)

    def decision(self, X):
        if X.ndim == 1:
            linear_output = X @ self.W.T + self.b
        else:
            linear_output = X @ self.W.T + self.b
        return self.sigmoid(linear_output)

    def predict(self, x):
        probabilities = self.decision(x)
        k = int(np.argmax(probabilities))
        return k, probabilities

    def fit_epoch(self, X, y):
        idxs = np.arange(len(y))
        np.random.shuffle(idxs)
        
        for i in idxs:
            xi = X[i]
            yi = y[i]
            
            linear_output = xi @ self.W.T + self.b
            probabilities = self.sigmoid(linear_output)
            
            target = np.zeros(self.n_classes)
            target[yi] = 1
            
            error = target - probabilities
            
            gradient = error * self.sigmoid_derivative(linear_output)
            
            self.W += self.lr * np.outer(gradient, xi)
            self.b += self.lr * gradient

    def evaluate(self, X, y):
        ok = 0
        for xi, yi in zip(X, y):
            k, _ = self.predict(xi)
            if k == yi:
                ok += 1
        return ok / max(1, len(y))

    def to_json(self):
        return {
            "W": self.W.tolist(),
            "b": self.b.tolist(),
            "n_classes": self.n_classes,
            "n_features": self.n_features
        }

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=2)

    @staticmethod
    def load(path):
        with open(path, "r") as f:
            data = json.load(f)
        m = OVRPerceptron(data["n_classes"], data["n_features"])
        m.W = np.array(data["W"], dtype=np.float32)
        m.b = np.array(data["b"], dtype=np.float32)
        return m


def limpiar_datos_entrenamiento(archivo_datos="datos_entrenamiento.json"):
    try:
        if os.path.exists(archivo_datos):
            os.remove(archivo_datos)
            print(f"✓ Archivo {archivo_datos} limpiado")
        else:
            print(f"✓ Archivo {archivo_datos} no existía, se creará nuevo")
    except Exception as e:
        print(f"Error al limpiar archivo {archivo_datos}: {e}")

def guardar_datos_acumulados(datos_acumulados, archivo_datos="datos_entrenamiento.json"):
    try:
        with open(archivo_datos, "w") as f:
            json.dump(datos_acumulados, f, indent=2)
        print(f"✓ Guardados {len(datos_acumulados)} datos en {archivo_datos}")
    except Exception as e:
        print(f"Error al guardar datos: {e}")

def verificar_datos_existentes(archivo_datos="datos_entrenamiento.json"):
    try:
        if not os.path.exists(archivo_datos):
            return False, 0
        
        with open(archivo_datos, "r") as f:
            datos = json.load(f)
        
        if not datos or len(datos) == 0:
            return False, 0
        
        return True, len(datos)
    except Exception as e:
        print(f"Error al verificar datos: {e}")
        return False, 0

def limpiar_todos_los_archivos():
    archivos_a_limpiar = [
        "datos_entrenamiento.json",
        "datos_entrenamiento_ejemplo.json", 
        "perceptron_entrenado.json",
        "perceptron_rojo.json",
        "perceptron_verde.json"
    ]
    
    print("=== LIMPIEZA INICIAL ===")
    print("Limpiando archivos JSON al inicio de la aplicación...")
    
    for archivo in archivos_a_limpiar:
        try:
            if os.path.exists(archivo):
                os.remove(archivo)
                print(f"✓ {archivo} eliminado")
            else:
                print(f"- {archivo} no existía")
        except Exception as e:
            print(f"✗ Error al eliminar {archivo}: {e}")
    
    print("✓ Limpieza completada\n")

def guardar_dato_rgb(rgb, etiqueta, archivo_datos="datos_entrenamiento.json", limpiar_primero=True):
    dato = {
        "rgb": rgb.tolist() if isinstance(rgb, np.ndarray) else rgb,
        "etiqueta": int(etiqueta),
        "timestamp": datetime.now().isoformat()
    }
    
    if limpiar_primero and not os.path.exists(archivo_datos):
        limpiar_datos_entrenamiento(archivo_datos)
    
    if os.path.exists(archivo_datos):
        with open(archivo_datos, "r") as f:
            datos = json.load(f)
    else:
        datos = []
    
    datos.append(dato)
    
    with open(archivo_datos, "w") as f:
        json.dump(datos, f, indent=2)
    
    print(f"Dato guardado: RGB={rgb}, Etiqueta={etiqueta}")


def cargar_datos_entrenamiento(archivo_datos="datos_entrenamiento.json"):
    if not os.path.exists(archivo_datos):
        print(f"Archivo {archivo_datos} no encontrado")
        return np.array([]), np.array([]), {}
    
    with open(archivo_datos, "r") as f:
        datos_completos = json.load(f)
    
    if isinstance(datos_completos, dict) and "datos" in datos_completos:
        datos = datos_completos["datos"]
        nombres_colores = datos_completos.get("nombres_colores", {})
    else:
        datos = datos_completos
        nombres_colores = {}
        
        for dato in datos:
            if "nombre_color" in dato and "etiqueta" in dato:
                etiqueta = dato["etiqueta"]
                nombre_color = dato["nombre_color"]
                if etiqueta not in nombres_colores:
                    nombres_colores[etiqueta] = nombre_color
    
    if not datos:
        return np.array([]), np.array([]), {}
    
    X = np.array([dato["rgb"] for dato in datos])
    y = np.array([dato["etiqueta"] for dato in datos])
    
    print(f"Cargados {len(datos)} datos de entrenamiento")
    return X, y, nombres_colores


def capturar_y_clasificar(enviar=False, modo_entrenamiento=False, etiqueta_manual=None):
    global perceptron_entrenado
    
    cap = cv2.VideoCapture(get_camera_url())
    if not cap.isOpened():
        print("Error al conectar con la cámara")
        return None

    ser = None
    if enviar:
        try:
            ser = serial.Serial("COM4", 9600, timeout=1)
            time.sleep(2)
        except Exception as e:
            print("Error al conectar con Arduino:", e)

    ret, frame = cap.read()
    if not ret:
        print("No se pudo capturar la imagen.")
        cap.release()
        if ser:
            ser.close()
        return None

    rgb = (
        np.array([frame[..., 2].mean(), frame[..., 1].mean(), frame[..., 0].mean()])
        / 255.0
    )
    
    if modo_entrenamiento:
        if etiqueta_manual is not None:
            guardar_dato_rgb(rgb, etiqueta_manual)
            print(f"RGB Capturado: {rgb}, Etiqueta guardada: {etiqueta_manual}")
        else:
            print(f"RGB Capturado: {rgb}")
            print("Presiona una tecla para continuar...")
            cv2.waitKey(0)
    else:
        clase = clasificar_cuatro_clases(rgb, perceptron_entrenado)
        resultado = clase + 1
        print(f"RGB Capturado: {rgb}, Clasificación: {resultado}")

        if ser:
            try:
                ser.write(f"{resultado}\n".encode())
                respuesta = ser.readline().decode().strip()
                print("Arduino respondió:", respuesta)
            except Exception as e:
                print("Error al enviar a Arduino:", e)
            finally:
                ser.close()

        cv2.putText(
            frame,
            f"Clase: {resultado}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Clasificacion", frame)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()
        cap.release()
        return resultado

    cv2.imshow("Captura de Datos", frame)
    cv2.waitKey(2000)
    cv2.destroyAllWindows()
    cap.release()
    return rgb


def recopilar_datos_entrenamiento():
    print("=== MODO RECOPILACIÓN DE DATOS ===")
    print("Instrucciones:")
    print("- Presiona '0' para etiqueta 0 (clase 1)")
    print("- Presiona '1' para etiqueta 1 (clase 2)")  
    print("- Presiona '2' para etiqueta 2 (clase 3)")
    print("- Presiona 'a' para captura automática (50 datos por clase)")
    print("- Presiona 'q' para salir")
    print("- Presiona 's' para capturar sin etiqueta")
    print("NOTA: Solo se entrenan 3 clases. La clase 4 (otros) se asigna automáticamente")
    
    while True:
        tecla = input("\nPresiona una tecla (0/1/2/a/s/q): ").strip().lower()
        
        if tecla == 'q':
            print("Saliendo del modo recopilación...")
            break
        elif tecla in ['0', '1', '2']:
            etiqueta = int(tecla)
            print(f"Capturando con etiqueta {etiqueta}...")
            capturar_y_clasificar(modo_entrenamiento=True, etiqueta_manual=etiqueta)
        elif tecla == 'a':
            print("Iniciando captura automática...")
            capturar_datos_automatico()
        elif tecla == 's':
            print("Capturando sin etiqueta...")
            capturar_y_clasificar(modo_entrenamiento=True)
        else:
            print("Tecla no válida. Usa 0, 1, 2, a, s, o q")


def capturar_datos_automatico(datos_por_clase=50, delay_segundos=1):
    print(f"=== CAPTURA AUTOMÁTICA ===")
    print(f"Se capturarán {datos_por_clase} datos por clase")
    print(f"Delay entre capturas: {delay_segundos} segundo(s)")
    print(f"Total de datos a capturar: {datos_por_clase * 3}")
    print("NOTA: Solo se capturan 3 clases. La clase 4 (otros) se asigna automáticamente")
    
    print("\nLimpiando datos anteriores...")
    limpiar_datos_entrenamiento()
    
    datos_acumulados = []
    
    cap = cv2.VideoCapture(get_camera_url())
    if not cap.isOpened():
        print("Error al conectar con la cámara")
        return
    
    try:
        for clase in range(3):
            print(f"\n--- CAPTURANDO CLASE {clase} ---")
            print(f"Coloca el objeto de la clase {clase} frente a la cámara")
            input("Presiona Enter cuando estés listo...")
            
            for i in range(datos_por_clase):
                print(f"Capturando dato {i+1}/{datos_por_clase} de la clase {clase}...")
                
                ret, frame = cap.read()
                if not ret:
                    print("Error al capturar frame")
                    continue
                
                rgb = (
                    np.array([frame[..., 2].mean(), frame[..., 1].mean(), frame[..., 0].mean()])
                    / 255.0
                )
                
                dato = {
                    "rgb": rgb.tolist() if isinstance(rgb, np.ndarray) else rgb,
                    "etiqueta": int(clase),
                    "timestamp": datetime.now().isoformat()
                }
                datos_acumulados.append(dato)
                
                cv2.putText(
                    frame,
                    f"Clase: {clase} - Dato: {i+1}/{datos_por_clase}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Captura Automatica", frame)
                cv2.waitKey(1)
                
                if i < datos_por_clase - 1:
                    time.sleep(delay_segundos)
            
            print(f"✓ Completada la clase {clase}")
            
            if clase < 2:
                print("Pausa entre clases...")
                time.sleep(2)
    
    except KeyboardInterrupt:
        print("\nCaptura interrumpida por el usuario")
    
    finally:
        cv2.destroyAllWindows()
        cap.release()
        print("\n=== CAPTURA COMPLETADA ===")
        
        if datos_acumulados:
            print(f"\nGuardando {len(datos_acumulados)} datos capturados...")
            guardar_datos_acumulados(datos_acumulados)
            
            print(f"\nTotal de datos capturados: {len(datos_acumulados)}")
            y = [dato["etiqueta"] for dato in datos_acumulados]
            for clase in np.unique(y):
                count = y.count(clase)
                print(f"  Clase {clase}: {count} muestras")
        else:
            print("No se capturaron datos")


def entrenar_perceptron_con_datos(archivo_datos="datos_entrenamiento.json", epochs=100):
    tiene_datos, num_datos = verificar_datos_existentes(archivo_datos)
    
    if tiene_datos:
        print(f"Usando {num_datos} datos existentes para entrenar...")
    else:
        print("No hay datos existentes, limpiando archivo...")
        limpiar_datos_entrenamiento(archivo_datos)
    
    X, y, nombres_colores = cargar_datos_entrenamiento(archivo_datos)
    
    if len(X) == 0:
        print("No hay datos de entrenamiento disponibles")
        return None
    
    print(f"Entrenando con {len(X)} datos...")
    
    if nombres_colores:
        print("Nombres de colores:")
        for clase in np.unique(y):
            nombre = nombres_colores.get(clase, f"Clase {clase}")
            print(f"  Clase {clase}: {nombre}")
    
    # Entrenar solo con 3 clases, pero el perceptrón tendrá 4 salidas
    perceptron = OVRPerceptron(n_classes=3, n_features=3)
    
    for epoch in range(epochs):
        perceptron.fit_epoch(X, y)
        
        if epoch % 10 == 0:
            acc = perceptron.evaluate(X, y)
            print(f"Época {epoch}: Precisión = {acc:.3f}")
    
    perceptron.save("perceptron_entrenado.json")
    
    print("Entrenamiento completado. Modelo guardado.")
    print("NOTA: El perceptrón está entrenado con 3 clases, pero puede clasificar en 4 clases")
    print("(la cuarta clase 'otros' se asigna automáticamente cuando la confianza es baja)")
    return perceptron


def clasificar_cuatro_clases(rgb, perceptron):
    if perceptron is None:
        print("Perceptrón no inicializado")
        return 0
    
    clase, probabilities = perceptron.predict(rgb)
    
    # Si la probabilidad máxima es menor a un umbral, clasificar como "otros" (clase 3)
    umbral_confianza = 0.6
    if probabilities[clase] < umbral_confianza:
        return 3  # Clase "otros"
    
    return clase


perceptron_entrenado = None

def generar_datos_ejemplo(n_datos_por_clase=50):
    np.random.seed(42)
    
    datos = []
    
    # Clase 0: Rojos
    for i in range(n_datos_por_clase):
        r = np.random.uniform(0.6, 1.0)
        g = np.random.uniform(0.0, 0.4)
        b = np.random.uniform(0.0, 0.4)
        rgb = np.array([r, g, b])
        
        datos.append({
            "rgb": rgb.tolist(),
            "etiqueta": 0,
            "timestamp": datetime.now().isoformat()
        })
    
    # Clase 1: Verdes
    for i in range(n_datos_por_clase):
        r = np.random.uniform(0.0, 0.4)
        g = np.random.uniform(0.6, 1.0)
        b = np.random.uniform(0.0, 0.4)
        rgb = np.array([r, g, b])
        
        datos.append({
            "rgb": rgb.tolist(),
            "etiqueta": 1,
            "timestamp": datetime.now().isoformat()
        })
    
    # Clase 2: Azules
    for i in range(n_datos_por_clase):
        r = np.random.uniform(0.0, 0.4)
        g = np.random.uniform(0.0, 0.4)
        b = np.random.uniform(0.6, 1.0)
        rgb = np.array([r, g, b])
        
        datos.append({
            "rgb": rgb.tolist(),
            "etiqueta": 2,
            "timestamp": datetime.now().isoformat()
        })
    
    # Clase 3: Otros (colores mixtos)
    for i in range(n_datos_por_clase):
        r = np.random.uniform(0.3, 0.7)
        g = np.random.uniform(0.3, 0.7)
        b = np.random.uniform(0.3, 0.7)
        rgb = np.array([r, g, b])
        
        datos.append({
            "rgb": rgb.tolist(),
            "etiqueta": 3,
            "timestamp": datetime.now().isoformat()
        })
    
    with open("datos_entrenamiento_ejemplo.json", "w") as f:
        json.dump(datos, f, indent=2)
    
    print(f"Generados {len(datos)} datos de ejemplo:")
    print(f"  Clase 0 (Rojos): {n_datos_por_clase} muestras")
    print(f"  Clase 1 (Verdes): {n_datos_por_clase} muestras") 
    print(f"  Clase 2 (Azules): {n_datos_por_clase} muestras")
    print(f"  Clase 3 (Otros): {n_datos_por_clase} muestras")
    print("Datos guardados en 'datos_entrenamiento_ejemplo.json'")
    
    return datos


def entrenar_perceptron_simple(archivo_datos="datos_entrenamiento_ejemplo.json", epochs=100):
    tiene_datos, num_datos = verificar_datos_existentes(archivo_datos)
    
    if tiene_datos:
        print(f"Usando {num_datos} datos existentes para entrenar...")
    else:
        print("No hay datos existentes, limpiando archivo...")
        limpiar_datos_entrenamiento(archivo_datos)
    
    X, y, nombres_colores = cargar_datos_entrenamiento(archivo_datos)
    
    if len(X) == 0:
        print("No hay datos de entrenamiento disponibles")
        return None
    
    print(f"Entrenando perceptrón con {len(X)} datos...")
    print(f"Clases disponibles: {np.unique(y)}")
    
    if nombres_colores:
        print("Nombres de colores:")
        for clase in np.unique(y):
            nombre = nombres_colores.get(clase, f"Clase {clase}")
            print(f"  Clase {clase}: {nombre}")
    
    # Entrenar solo con 3 clases
    perceptron = OVRPerceptron(n_classes=3, n_features=3, lr=0.1)
    
    for epoch in range(epochs):
        perceptron.fit_epoch(X, y)
        
        if epoch % 20 == 0:
            accuracy = perceptron.evaluate(X, y)
            print(f"Época {epoch}: Precisión = {accuracy:.3f}")
    
    perceptron.save("perceptron_entrenado.json")
    
    final_accuracy = perceptron.evaluate(X, y)
    print(f"\nEntrenamiento completado!")
    print(f"Precisión final: {final_accuracy:.3f}")
    print("Modelo guardado en 'perceptron_entrenado.json'")
    print("NOTA: El perceptrón está entrenado con 3 clases, pero puede clasificar en 4 clases")
    print("(la cuarta clase 'otros' se asigna automáticamente cuando la confianza es baja)")
    
    return perceptron


def clasificar_dato_nuevo(rgb, perceptron):
    if perceptron is None:
        print("Perceptrón no inicializado")
        return None
    
    if isinstance(rgb, (list, tuple)):
        rgb = np.array(rgb)
    
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    
    clase, probabilities = perceptron.predict(rgb)
    
    _, _, nombres_colores = cargar_datos_entrenamiento("datos_entrenamiento.json")
    
    print(f"\nDato RGB: [{rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f}]")
    nombre_color = nombres_colores.get(clase, f"Clase {clase}")
    print(f"Clasificación: {nombre_color} (Clase {clase})")
    print("Probabilidades por clase (sigmoide):")
    for i, prob in enumerate(probabilities):
        nombre_clase = nombres_colores.get(i, f"Clase {i}")
        print(f"  {nombre_clase}: {prob:.3f} ({prob*100:.1f}%)")
    
    return clase, probabilities


def crear_dato_aleatorio():
    rgb = np.random.uniform(0, 1, 3)
    return rgb


def tomar_clases():
    print("=== TOMAR CLASES ===")
    print("Vas a capturar 50 datos por clase (3 clases en total)")
    print("Para cada captura, te preguntaré qué color es")
    print("NOTA: Solo se entrenan 3 clases. La clase 4 (otros) se asigna automáticamente")
    
    print("\nLimpiando datos anteriores...")
    limpiar_datos_entrenamiento()
    
    datos_acumulados = []
    nombres_colores = {}
    
    print("Intentando conectar con la cámara...")
    cap = cv2.VideoCapture(get_camera_url())
    
    if not cap.isOpened():
        print("Error al conectar con la cámara")
        print("Verifica que:")
        print("1. La cámara del celular esté encendida")
        print("2. Estés conectado a la misma red WiFi")
        print(f"3. La URL sea correcta: {get_camera_url()}")
        print("4. La app de cámara IP esté funcionando en el celular")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("Probando captura de imagen...")
    ret, test_frame = cap.read()
    if not ret:
        print("Error: No se puede capturar imagen de la cámara")
        print("Verifica que la app de cámara IP esté transmitiendo")
        cap.release()
        return
    
    if test_frame is None or test_frame.size == 0:
        print("Error: La imagen está vacía")
        cap.release()
        return
    
    print(f"✓ Cámara conectada correctamente. Resolución: {test_frame.shape}")
    cv2.destroyAllWindows()
    
    try:
        for clase in range(3):
            print(f"\n--- CLASE {clase} ---")
            color_nombre = input(f"¿Qué color vas a capturar para la clase {clase}? (ej: rojo, verde, azul): ").strip()
            print(f"Capturando 50 datos para {color_nombre} (clase {clase})")
            
            nombres_colores[clase] = color_nombre
            
            print("\n¡Enfoca la cámara en el objeto del color!")
            print("Presiona ENTER cuando estés listo para empezar...")
            
            print("Iniciando ventana de enfoque...")
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        print("Error al leer frame, reintentando...")
                        time.sleep(0.1)
                        continue
                    
                    if frame is None:
                        print("Frame es None, reintentando...")
                        time.sleep(0.1)
                        continue
                    
                    try:
                        h, w = frame.shape[:2]
                        center_x, center_y = w // 2, h // 2
                        rect_size = 100
                        
                        x1 = center_x - rect_size // 2
                        y1 = center_y - rect_size // 2
                        x2 = center_x + rect_size // 2
                        y2 = center_y + rect_size // 2
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        cv2.line(frame, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 0), 2)
                        cv2.line(frame, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 0), 2)
                        
                        cv2.putText(frame, f"ENFOQUE: {color_nombre} (Clase {clase})", 
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(frame, "Presiona ENTER para empezar", 
                                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        cv2.putText(frame, "Presiona ESC para cancelar", 
                                   (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        
                        cv2.imshow("Enfoque de Camara", frame)
                        
                    except Exception as e:
                        print(f"Error al dibujar en frame: {e}")
                        continue
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == 13:
                        break
                    elif key == 27:
                        print("Captura cancelada")
                        return
                        
            except Exception as e:
                print(f"Error en ventana de enfoque: {e}")
                print("Saltando ventana de enfoque...")
            
            cv2.destroyAllWindows()
            print("¡Empezando captura!")
            
            for i in range(50):
                print(f"Capturando dato {i+1}/50...")
                
                try:
                    ret, frame = cap.read()
                    if not ret:
                        print(f"Error al capturar frame {i+1}, reintentando...")
                        time.sleep(0.5)
                        continue
                    
                    if frame is None:
                        print(f"Frame {i+1} es None, reintentando...")
                        time.sleep(0.5)
                        continue
                    
                    try:
                        rgb = (
                            np.array([frame[..., 2].mean(), frame[..., 1].mean(), frame[..., 0].mean()])
                            / 255.0
                        )
                    except Exception as e:
                        print(f"Error al calcular RGB: {e}")
                        continue
                    
                    try:
                        dato = {
                            "rgb": rgb.tolist() if isinstance(rgb, np.ndarray) else rgb,
                            "etiqueta": int(clase),
                            "nombre_color": nombres_colores[clase],
                            "timestamp": datetime.now().isoformat()
                        }
                        datos_acumulados.append(dato)
                        print(f"✓ Dato {i+1} capturado: RGB={rgb}")
                    except Exception as e:
                        print(f"Error al procesar dato {i+1}: {e}")
                        continue
                    
                    try:
                        h, w = frame.shape[:2]
                        center_x, center_y = w // 2, h // 2
                        rect_size = 100
                        
                        x1 = center_x - rect_size // 2
                        y1 = center_y - rect_size // 2
                        x2 = center_x + rect_size // 2
                        y2 = center_y + rect_size // 2
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        cv2.line(frame, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 0), 2)
                        cv2.line(frame, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 0), 2)
                        
                        cv2.putText(
                            frame,
                            f"{color_nombre} (Clase {clase}) - Dato: {i+1}/50",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2,
                        )
                        
                        cv2.putText(
                            frame,
                            f"RGB: [{rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f}]",
                            (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2,
                        )
                        
                        cv2.imshow("Captura de Datos", frame)
                        cv2.waitKey(1)
                        
                    except Exception as e:
                        print(f"Error al mostrar imagen {i+1}: {e}")
                    
                    time.sleep(0.2)
                    
                except Exception as e:
                    print(f"Error general en dato {i+1}: {e}")
                    print("Continuando con el siguiente dato...")
                    continue
            
            print(f"✓ Completada la clase {clase} ({color_nombre})")
            
            cv2.destroyAllWindows()
            cap.release()
            print("Cámara cerrada. Preparando para la siguiente clase...")
            
            if clase < 2:
                print("Pausa antes de la siguiente clase...")
                input("Presiona Enter cuando estés listo para la siguiente clase...")
                
                print("Reabriendo cámara...")
                cap = cv2.VideoCapture(get_camera_url())
                if not cap.isOpened():
                    print("Error al reconectar con la cámara")
                    print("Verifica que la app de cámara IP esté funcionando")
                    return
                
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                print("✓ Cámara reconectada")
    
    except KeyboardInterrupt:
        print("\nCaptura interrumpida por el usuario")
    except Exception as e:
        print(f"\nError general en la captura: {e}")
        print("Verifica la conexión de la cámara y vuelve a intentar")
    
    finally:
        try:
            if 'cap' in locals() and cap.isOpened():
                cv2.destroyAllWindows()
                cap.release()
                print("Cámara cerrada definitivamente")
        except:
            pass
        
        print("\n=== CAPTURA COMPLETADA ===")
        
        if datos_acumulados:
            print(f"\nGuardando {len(datos_acumulados)} datos capturados...")
            guardar_datos_acumulados(datos_acumulados)
            
            print(f"\nTotal de datos capturados: {len(datos_acumulados)}")
            y = [dato["etiqueta"] for dato in datos_acumulados]
            for clase in np.unique(y):
                count = y.count(clase)
                print(f"  Clase {clase}: {count} muestras")
        else:
            print("No se capturaron datos")


def entrenar_perceptron():
    global perceptron_entrenado
    print("=== ENTRENAR PERCEPTRÓN ===")
    
    if not os.path.exists("datos_entrenamiento.json"):
        print("No hay datos de entrenamiento disponibles.")
        print("Primero debes tomar clases (opción 1)")
        return
    
    print("Entrenando perceptrón con datos existentes...")
    perceptron_entrenado = entrenar_perceptron_simple("datos_entrenamiento.json")
    
    if perceptron_entrenado is not None:
        print("\n✓ Proceso completado! El perceptrón está listo para clasificar.")
    else:
        print("\n✗ Error en el entrenamiento")


def clasificar_una_clase():
    global perceptron_entrenado
    print("=== CLASIFICAR UNA CLASE ===")
    
    if not os.path.exists("perceptron_entrenado.json"):
        print("Primero debes entrenar el perceptrón (opción 2)")
        return
    
    try:
        perceptron_entrenado = OVRPerceptron.load("perceptron_entrenado.json")
        print("✓ Modelo cargado correctamente")
    except Exception as e:
        print(f"Error al cargar el modelo: {e}")
        return
    
    print("Iniciando cámara para clasificación...")
    cap = cv2.VideoCapture(get_camera_url())
    
    if not cap.isOpened():
        print("Error al conectar con la cámara")
        print("Verifica que la cámara esté conectada y funcionando")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("Cámara lista. Presiona ENTER para capturar y clasificar, ESC para salir")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error al leer frame")
                continue
            
            if frame is None:
                continue
            
            try:
                h, w = frame.shape[:2]
                center_x, center_y = w // 2, h // 2
                rect_size = 100
                
                x1 = center_x - rect_size // 2
                y1 = center_y - rect_size // 2
                x2 = center_x + rect_size // 2
                y2 = center_y + rect_size // 2
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                cv2.line(frame, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 0), 2)
                cv2.line(frame, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 0), 2)
                
                cv2.putText(frame, "CLASIFICACION EN TIEMPO REAL", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, "ENTER: Capturar y clasificar", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, "ESC: Salir", 
                           (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow("Clasificacion en Tiempo Real", frame)
                
            except Exception as e:
                print(f"Error al dibujar: {e}")
                continue
            
            key = cv2.waitKey(1) & 0xFF
            if key == 13:
                print("\n--- CAPTURANDO Y CLASIFICANDO ---")
                
                rgb = (
                    np.array([frame[..., 2].mean(), frame[..., 1].mean(), frame[..., 0].mean()])
                    / 255.0
                )
                
                clase = clasificar_cuatro_clases(rgb, perceptron_entrenado)
                _, probabilities = perceptron_entrenado.predict(rgb)
                
                _, _, nombres_colores = cargar_datos_entrenamiento("datos_entrenamiento.json")
                
                print(f"Dato RGB capturado: [{rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f}]")
                nombre_color = nombres_colores.get(clase, f"Clase {clase}")
                print(f"Clasificación: {nombre_color} (Clase {clase})")
                print("Probabilidades por clase (sigmoide):")
                for i, prob in enumerate(probabilities):
                    nombre_clase = nombres_colores.get(i, f"Clase {i}")
                    print(f"  {nombre_clase}: {prob:.3f} ({prob*100:.1f}%)")
                
                cv2.putText(frame, f"RESULTADO: {nombre_color}", 
                           (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, f"Confianza: {probabilities[clase]*100:.1f}%", 
                           (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                cv2.imshow("Clasificacion en Tiempo Real", frame)
                cv2.waitKey(3000)
                
                print("Presiona ENTER para clasificar otro objeto, ESC para salir")
                
            elif key == 27:
                print("Saliendo de la clasificación...")
                break
    
    except KeyboardInterrupt:
        print("\nClasificación interrumpida por el usuario")
    except Exception as e:
        print(f"Error durante la clasificación: {e}")
    
    finally:
        cv2.destroyAllWindows()
        cap.release()
        print("Cámara cerrada")


def ver_estadisticas_datos():
    print("=== ESTADÍSTICAS DE DATOS ===")
    
    X, y, nombres_colores = cargar_datos_entrenamiento("datos_entrenamiento.json")
    
    if len(X) > 0:
        print(f"\nTotal de datos: {len(X)}")
        print(f"Clases disponibles: {np.unique(y)}")
        print("\nDistribución por clase:")
        
        for clase in np.unique(y):
            count = np.sum(y == clase)
            nombre_color = nombres_colores.get(clase, f"Clase {clase}")
            print(f"  {nombre_color} (Clase {clase}): {count} muestras")
        
        print(f"\nPromedio RGB por clase:")
        for clase in np.unique(y):
            indices_clase = y == clase
            rgb_promedio = X[indices_clase].mean(axis=0)
            nombre_color = nombres_colores.get(clase, f"Clase {clase}")
            print(f"  {nombre_color}: R={rgb_promedio[0]:.3f}, G={rgb_promedio[1]:.3f}, B={rgb_promedio[2]:.3f}")
        
        print(f"\nRango RGB por clase:")
        for clase in np.unique(y):
            indices_clase = y == clase
            rgb_min = X[indices_clase].min(axis=0)
            rgb_max = X[indices_clase].max(axis=0)
            nombre_color = nombres_colores.get(clase, f"Clase {clase}")
            print(f"  {nombre_color}:")
            print(f"    R: [{rgb_min[0]:.3f}, {rgb_max[0]:.3f}]")
            print(f"    G: [{rgb_min[1]:.3f}, {rgb_max[1]:.3f}]")
            print(f"    B: [{rgb_min[2]:.3f}, {rgb_max[2]:.3f}]")
    else:
        print("No hay datos disponibles. Usa las funciones de captura para recopilar datos.")


def mostrar_grafica_entrenamiento_3d():
    """Muestra una gráfica 3D del entrenamiento del perceptrón con los datos RGB"""
    print("=== GRÁFICA 3D DEL ENTRENAMIENTO ===")
    
    # Cargar datos de entrenamiento
    X, y, nombres_colores = cargar_datos_entrenamiento("datos_entrenamiento.json")
    
    if len(X) == 0:
        print("No hay datos de entrenamiento disponibles.")
        print("Primero debes tomar clases (opción 1) para generar la gráfica.")
        return
    
    # Crear la figura 3D
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Colores para cada clase
    colores_clase = ['red', 'blue', 'green', 'orange']
    nombres_clase = []
    
    # Graficar cada clase con un color diferente
    for clase in np.unique(y):
        indices_clase = y == clase
        x_clase = X[indices_clase]
        
        # Usar el color correspondiente a la clase
        color = colores_clase[clase] if clase < len(colores_clase) else 'gray'
        nombre_color = nombres_colores.get(clase, f"Clase {clase}")
        nombres_clase.append(nombre_color)
        
        # Graficar puntos RGB en 3D
        ax.scatter(x_clase[:, 0], x_clase[:, 1], x_clase[:, 2], 
                  c=color, label=f'{nombre_color} (Clase {clase})', 
                  alpha=0.7, s=50)
    
    # Configurar ejes
    ax.set_xlabel('Componente Roja (R)', fontsize=12)
    ax.set_ylabel('Componente Verde (G)', fontsize=12)
    ax.set_zlabel('Componente Azul (B)', fontsize=12)
    ax.set_title('Distribución 3D de Datos de Entrenamiento\n(Clasificación de 4 Clases con Perceptrón)', 
                fontsize=14, fontweight='bold')
    
    # Agregar leyenda
    ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0))
    
    # Configurar límites de los ejes
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    
    # Agregar grid
    ax.grid(True, alpha=0.3)
    
    # Agregar líneas de los ejes
    # Eje X (Rojo) - línea roja
    ax.plot([0, 1], [0, 0], [0, 0], 'r-', linewidth=3, alpha=0.8, label='Eje X (Rojo)')
    
    # Eje Y (Verde) - línea verde  
    ax.plot([0, 0], [0, 1], [0, 0], 'g-', linewidth=3, alpha=0.8, label='Eje Y (Verde)')
    
    # Eje Z (Azul) - línea azul
    ax.plot([0, 0], [0, 0], [0, 1], 'b-', linewidth=3, alpha=0.8, label='Eje Z (Azul)')
    
    # Agregar flechas en los extremos de los ejes
    ax.quiver(0, 0, 0, 1, 0, 0, color='red', arrow_length_ratio=0.1, linewidth=2)
    ax.quiver(0, 0, 0, 0, 1, 0, color='green', arrow_length_ratio=0.1, linewidth=2)
    ax.quiver(0, 0, 0, 0, 0, 1, color='blue', arrow_length_ratio=0.1, linewidth=2)
    
    # Mostrar información adicional
    print(f"\nDatos mostrados en la gráfica:")
    print(f"Total de puntos: {len(X)}")
    for clase in np.unique(y):
        count = np.sum(y == clase)
        nombre_color = nombres_colores.get(clase, f"Clase {clase}")
        print(f"  {nombre_color}: {count} puntos")
    
    print(f"\nEjes de la gráfica:")
    print(f"  X (Rojo): 0.0 - 1.0")
    print(f"  Y (Verde): 0.0 - 1.0") 
    print(f"  Z (Azul): 0.0 - 1.0")
    
    # Mostrar la gráfica
    plt.tight_layout()
    plt.show()
    
    print("\n✓ Gráfica 3D mostrada exitosamente")
    print("La gráfica muestra la distribución de los datos RGB en el espacio 3D,")
    print("donde cada punto representa un color capturado y su color indica la clase asignada.")


def probar_camara():
    print("=== PROBAR CÁMARA ===")
    
    urls_camara = [
        get_camera_url(),
        f"http://{CAMERA_IP}:{CAMERA_PORT}/videofeed",
        f"http://{CAMERA_IP}:{CAMERA_PORT}/",
        f"http://{CAMERA_IP}:{CAMERA_PORT}/stream"
    ]
    
    for i, url in enumerate(urls_camara):
        print(f"\nProbando URL {i+1}: {url}")
        cap = cv2.VideoCapture(url)
        
        if cap.isOpened():
            print("✓ Conexión exitosa")
            
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"✓ Imagen capturada. Resolución: {frame.shape}")
                print(f"✓ Valores RGB promedio: R={frame[..., 2].mean()/255:.3f}, G={frame[..., 1].mean()/255:.3f}, B={frame[..., 0].mean()/255:.3f}")
                
                cv2.imshow(f"Camara Test - URL {i+1}", frame)
                print("Mostrando imagen por 3 segundos...")
                cv2.waitKey(3000)
                cv2.destroyAllWindows()
                
                cap.release()
                print(f"✓ Esta URL funciona: {url}")
                return url
            else:
                print("✗ No se puede capturar imagen")
        else:
            print("✗ No se puede conectar")
        
        cap.release()
    
    print("\n✗ Ninguna URL funcionó. Verifica:")
    print("1. Que el celular esté conectado a la misma red WiFi")
    print("2. Que la app de cámara IP esté funcionando")
    print("3. Que la IP del celular sea correcta")
    print("4. Que el puerto 8080 esté disponible")
    
    return None


def main():
    print("=== PERCEPTRÓN PARA CLASIFICACIÓN INTELIGENTE ===")
    print("Con función sigmoide y captura de datos reales")
    print("Entrenamiento: 3 clases específicas")
    print("Clasificación: 3 clases + 1 clase 'otros' (automática)")
    
    limpiar_todos_los_archivos()
    
    while True:
        print("\nMenú:")
        print("1. Tomar clases (capturar 50 datos por clase - 3 clases)")
        print("2. Entrenar perceptrón")
        print("3. Clasificar una clase")
        print("4. Ver estadísticas de datos")
        print("5. Mostrar gráfica 3D del entrenamiento")
        print("6. Probar cámara (diagnóstico)")
        print("7. Cambiar IP de cámara")
        print("8. Salir")
        
        opcion = input("\nSelecciona una opción (1-8): ").strip()
        
        if opcion == "1":
            tomar_clases()
            
        elif opcion == "2":
            entrenar_perceptron()
            
        elif opcion == "3":
            clasificar_una_clase()
            
        elif opcion == "4":
            ver_estadisticas_datos()
            
        elif opcion == "5":
            mostrar_grafica_entrenamiento_3d()
            
        elif opcion == "6":
            probar_camara()
            
        elif opcion == "7":
            cambiar_ip_camara()
                
        elif opcion == "8":
            print("Saliendo...")
            break
            
        else:
            print("Opción no válida")


if __name__ == "__main__":
    main()
