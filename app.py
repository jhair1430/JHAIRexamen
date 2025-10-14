from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import os, datetime, cv2, numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans
import mysql.connector
import logging
from collections import Counter
import colorsys
from scipy.spatial.distance import cdist
import json

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

logging.basicConfig(level=logging.INFO)

# --- CARGA SEGURA DEL MODELO YOLO ---
try:
    model = YOLO('yolov8n.pt')
    logging.info("✅ Modelo YOLO cargado correctamente.")
except Exception as e:
    logging.error(f"❌ Error cargando el modelo YOLO: {e}")
    model = None

DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "tu_password",
    "database": "detecciones_db"
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ['jpg', 'jpeg', 'png', 'mp4', 'avi', 'mov', 'mkv']

def detect_people_in_image(img):
    """Detecta personas en la imagen usando YOLO"""
    if model is None:
        return []
    
    try:
        results = model(img)
        people_detections = []
        
        if results and len(results[0].boxes) > 0:
            for i, box in enumerate(results[0].boxes):
                class_id = int(box.cls[0].cpu().numpy())
                class_name = results[0].names[class_id]
                
                # Solo detectar personas (class_id 0 en COCO dataset)
                if class_id == 0:  # 'person' en COCO
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    confidence = float(box.conf[0].cpu().numpy())
                    
                    # Extraer región de la persona
                    person_crop = img[y1:y2, x1:x2]
                    
                    if person_crop.size > 0:
                        # Análisis de colores de la ropa
                        color_analysis = compute_advanced_colors(person_crop)
                        
                        person_data = {
                            'id': i + 1,
                            'class': 'persona',
                            'confidence': confidence,
                            'bbox': {
                                'x1': int(x1), 'y1': int(y1),
                                'x2': int(x2), 'y2': int(y2),
                                'width': int(x2 - x1), 'height': int(y2 - y1),
                                'center': {'x': int((x1 + x2) / 2), 'y': int((y1 + y2) / 2)}
                            },
                            'color_analysis': color_analysis,
                            'estimated_height': int(y2 - y1),  # Altura estimada en píxeles
                            'estimated_width': int(x2 - x1)   # Ancho estimado en píxeles
                        }
                        
                        people_detections.append(person_data)
        
        return people_detections
    
    except Exception as e:
        logging.error(f"Error detectando personas: {e}")
        return []

def process_video_frame(frame):
    """Procesa un frame de video para detectar formas y personas"""
    try:
        # Detectar formas geométricas
        shapes_detected = detect_shapes_in_full_image(frame)
        
        # Detectar personas
        people_detected = detect_people_in_image(frame)
        
        # Crear imagen anotada
        annotated_frame = frame.copy()
        
        # Dibujar formas
        for shape in shapes_detected:
            bbox = shape['bbox']
            x, y, w, h = bbox['x'], bbox['y'], bbox['width'], bbox['height']
            
            # Dibujar bounding box verde para formas
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Crear etiqueta
            label = f"{shape['id']}. {shape['shape']} | {shape['color']}"
            
            # Dibujar texto
            cv2.putText(annotated_frame, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Dibujar personas
        for person in people_detected:
            bbox = person['bbox']
            x1, y1, x2, y2 = bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']
            
            # Dibujar bounding box azul para personas
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            
            # Crear etiqueta
            label = f"Persona {person['id']} | {person['color_analysis']['color_name']}"
            
            # Dibujar texto
            cv2.putText(annotated_frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        return {
            'shapes': shapes_detected,
            'people': people_detected,
            'annotated_frame': annotated_frame,
            'total_detections': len(shapes_detected) + len(people_detected)
        }
    
    except Exception as e:
        logging.error(f"Error procesando frame: {e}")
        return {
            'shapes': [],
            'people': [],
            'annotated_frame': frame,
            'total_detections': 0
        }

def compute_advanced_colors(crop):
    """Análisis avanzado de colores optimizado para formas geométricas"""
    img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    
    # Preprocesamiento específico para formas geométricas
    # Reducir ruido y mejorar contraste
    img_processed = cv2.bilateralFilter(img, 9, 75, 75)
    
    # Método 1: K-means con más clusters y mejor inicialización
    img_reshaped = img_processed.reshape((-1, 3))
    
    # Usar más clusters para mejor precisión
    kmeans = KMeans(n_clusters=8, n_init=20, random_state=42, max_iter=300)
    kmeans.fit(img_reshaped)
    
    # Obtener colores dominantes
    colors_rgb = kmeans.cluster_centers_.astype(int)
    labels = kmeans.labels_
    counts = Counter(labels)
    
    # Ordenar por frecuencia
    sorted_colors = sorted(zip(colors_rgb, counts.values()), key=lambda x: x[1], reverse=True)
    
    # Filtrar colores muy similares para evitar duplicados
    filtered_colors = []
    for color, count in sorted_colors:
        is_duplicate = False
        for existing_color, _ in filtered_colors:
            # Calcular distancia euclidiana entre colores
            distance = np.sqrt(np.sum((np.array(color) - np.array(existing_color))**2))
            if distance < 30:  # Umbral de similitud
                is_duplicate = True
                break
        if not is_duplicate:
            filtered_colors.append((color, count))
    
    # Tomar los primeros 5 colores únicos
    filtered_colors = filtered_colors[:5]
    
    # Convertir a diferentes formatos
    dominant_rgb = filtered_colors[0][0]
    dominant_hsv = colorsys.rgb_to_hsv(dominant_rgb[0]/255, dominant_rgb[1]/255, dominant_rgb[2]/255)
    
    # Clasificar color por nombre con rangos mejorados
    color_name = classify_color_name_improved(dominant_rgb)
    
    # Método 2: Análisis de histograma mejorado
    hist_r = cv2.calcHist([img_processed], [0], None, [256], [0, 256])
    hist_g = cv2.calcHist([img_processed], [1], None, [256], [0, 256])
    hist_b = cv2.calcHist([img_processed], [2], None, [256], [0, 256])
    
    peak_r = np.argmax(hist_r)
    peak_g = np.argmax(hist_g)
    peak_b = np.argmax(hist_b)
    
    # Método 3: Análisis de color dominante por región central
    h, w = img.shape[:2]
    center_region = img[h//4:3*h//4, w//4:3*w//4]
    if center_region.size > 0:
        center_colors = center_region.reshape((-1, 3))
        center_mean = np.mean(center_colors, axis=0).astype(int)
        center_color_name = classify_color_name_improved(center_mean)
    else:
        center_color_name = color_name
    
    return {
        'dominant_rgb': f"rgb({dominant_rgb[0]},{dominant_rgb[1]},{dominant_rgb[2]})",
        'dominant_hsv': f"hsv({dominant_hsv[0]:.2f},{dominant_hsv[1]:.2f},{dominant_hsv[2]:.2f})",
        'color_name': color_name,
        'center_color_name': center_color_name,
        'all_colors': [f"rgb({c[0]},{c[1]},{c[2]})" for c, _ in filtered_colors],
        'color_distribution': [count for _, count in filtered_colors],
        'histogram_peaks': f"rgb({peak_r},{peak_g},{peak_b})",
        'confidence': min(len(filtered_colors) / 5.0, 1.0)  # Confianza basada en diversidad de colores
    }

def classify_color_name_improved(rgb):
    """Clasificación mejorada de colores con rangos más precisos"""
    r, g, b = rgb
    
    # Normalizar valores
    total = r + g + b
    if total == 0:
        return 'negro'
    
    r_norm = r / total
    g_norm = g / total
    b_norm = b / total
    
    # Definir rangos de colores mejorados
    color_ranges = {
        'rojo': {
            'rgb_range': [(150, 0, 0), (255, 100, 100)],
            'hsv_range': [(0, 0.3, 0.3), (20, 1.0, 1.0)],
            'dominance': r > g + 50 and r > b + 50
        },
        'verde': {
            'rgb_range': [(0, 120, 0), (100, 255, 100)],
            'hsv_range': [(60, 0.3, 0.3), (120, 1.0, 1.0)],
            'dominance': g > r + 30 and g > b + 30
        },
        'azul': {
            'rgb_range': [(0, 0, 120), (100, 100, 255)],
            'hsv_range': [(200, 0.3, 0.3), (260, 1.0, 1.0)],
            'dominance': b > r + 30 and b > g + 30
        },
        'amarillo': {
            'rgb_range': [(200, 200, 0), (255, 255, 100)],
            'hsv_range': [(40, 0.3, 0.3), (80, 1.0, 1.0)],
            'dominance': r > 150 and g > 150 and b < 100
        },
        'naranja': {
            'rgb_range': [(255, 150, 0), (255, 200, 100)],
            'hsv_range': [(15, 0.3, 0.3), (35, 1.0, 1.0)],
            'dominance': r > g + 50 and g > b + 50 and r > 200
        },
        'morado': {
            'rgb_range': [(120, 0, 120), (200, 100, 200)],
            'hsv_range': [(260, 0.3, 0.3), (320, 1.0, 1.0)],
            'dominance': r > 100 and b > 100 and g < 100
        },
        'rosa': {
            'rgb_range': [(255, 100, 150), (255, 150, 200)],
            'hsv_range': [(320, 0.3, 0.3), (360, 1.0, 1.0)],
            'dominance': r > 200 and g > 80 and b > 100
        },
        'marrón': {
            'rgb_range': [(100, 50, 0), (150, 100, 50)],
            'hsv_range': [(20, 0.3, 0.3), (40, 1.0, 0.6)],
            'dominance': r > 80 and g > 40 and b < 60
        },
        'gris': {
            'rgb_range': [(100, 100, 100), (200, 200, 200)],
            'hsv_range': [(0, 0, 0.3), (360, 0.1, 0.8)],
            'dominance': abs(r - g) < 30 and abs(g - b) < 30 and abs(r - b) < 30
        },
        'negro': {
            'rgb_range': [(0, 0, 0), (50, 50, 50)],
            'hsv_range': [(0, 0, 0), (360, 1.0, 0.2)],
            'dominance': r < 50 and g < 50 and b < 50
        },
        'blanco': {
            'rgb_range': [(200, 200, 200), (255, 255, 255)],
            'hsv_range': [(0, 0, 0.8), (360, 0.1, 1.0)],
            'dominance': r > 200 and g > 200 and b > 200
        }
    }
    
    # Convertir a HSV para mejor clasificación
    hsv = colorsys.rgb_to_hsv(r/255, g/255, b/255)
    h, s, v = hsv[0] * 360, hsv[1], hsv[2]
    
    best_match = 'color_desconocido'
    best_score = 0
    
    for color_name, ranges in color_ranges.items():
        score = 0
        
        # Verificar rango RGB
        rgb_min, rgb_max = ranges['rgb_range']
        if (rgb_min[0] <= r <= rgb_max[0] and 
            rgb_min[1] <= g <= rgb_max[1] and 
            rgb_min[2] <= b <= rgb_max[2]):
            score += 0.4
        
        # Verificar rango HSV
        hsv_min, hsv_max = ranges['hsv_range']
        if (hsv_min[0] <= h <= hsv_max[0] and 
            hsv_min[1] <= s <= hsv_max[1] and 
            hsv_min[2] <= v <= hsv_max[2]):
            score += 0.4
        
        # Verificar dominancia
        if ranges['dominance']:
            score += 0.2
        
        if score > best_score:
            best_score = score
            best_match = color_name
    
    # Si no hay coincidencia clara, usar análisis de dominancia
    if best_score < 0.6:
        if r > g + 50 and r > b + 50:
            return 'rojo'
        elif g > r + 30 and g > b + 30:
            return 'verde'
        elif b > r + 30 and b > g + 30:
            return 'azul'
        elif r > 150 and g > 150 and b < 100:
            return 'amarillo'
        elif r > 200 and g > 200 and b > 200:
            return 'blanco'
        elif r < 50 and g < 50 and b < 50:
            return 'negro'
    
    return best_match

def detect_shapes_in_full_image(img):
    """Detecta todas las formas geométricas directamente en la imagen completa"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Preprocesamiento mejorado
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Múltiples métodos de detección de bordes
    edges_canny = cv2.Canny(blur, 30, 100)
    edges_sobel = cv2.Sobel(blur, cv2.CV_64F, 1, 1, ksize=3)
    edges_sobel = np.uint8(np.absolute(edges_sobel))
    edges_laplacian = cv2.Laplacian(blur, cv2.CV_64F)
    edges_laplacian = np.uint8(np.absolute(edges_laplacian))
    
    # Combinar métodos
    edges_combined = cv2.addWeighted(edges_canny, 0.5, edges_sobel, 0.3, 0)
    edges_combined = cv2.addWeighted(edges_combined, 0.8, edges_laplacian, 0.2, 0)
    
    # Morfología para mejorar contornos
    kernel = np.ones((3,3), np.uint8)
    edges_combined = cv2.morphologyEx(edges_combined, cv2.MORPH_CLOSE, kernel)
    
    # Detectar contornos
    contours, _ = cv2.findContours(edges_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    shapes_detected = []
    min_area = 500  # Área mínima para considerar una forma
    
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
            
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        
        # Métricas de forma
        circularity = 4 * np.pi * area / (perimeter ** 2)
        
        # Aproximación poligonal
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)
        
        # Rectángulo delimitador
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h if h > 0 else 1
        
        # Análisis de convexidad
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0
        
        # Análisis específico de rectángulos
        rect_analysis = analyze_rectangle_precision(contour, area, perimeter, aspect_ratio, vertices)
        
        # Clasificación de formas
        shape_info = classify_shape_advanced(
            circularity, vertices, aspect_ratio, convexity, area, perimeter, rect_analysis
        )
        
        # Solo incluir formas geométricas claras
        if shape_info['confidence'] > 0.6 and shape_info['name'] in ['círculo', 'cuadrado', 'rectángulo', 'triángulo', 'pentágono', 'hexágono']:
            # Obtener color dominante de la región con análisis mejorado
            roi = img[y:y+h, x:x+w]
            if roi.size > 0:
                color_analysis = compute_advanced_colors(roi)
                
                # Análisis adicional específico para formas verdes
                # Verificar si realmente es verde usando múltiples métodos
                final_color = verify_green_color(roi, color_analysis)
                
                shape_data = {
                    'id': len(shapes_detected) + 1,
                    'shape': shape_info['name'],
                    'confidence': shape_info['confidence'],
                    'color': final_color,
                    'color_rgb': color_analysis['dominant_rgb'],
                    'bbox': {
                        'x': int(x), 'y': int(y), 
                        'width': int(w), 'height': int(h),
                        'center': {'x': int(x + w/2), 'y': int(y + h/2)}
                    },
                    'properties': {
                        'area': float(area),
                        'perimeter': float(perimeter),
                        'circularity': float(circularity),
                        'vertices': vertices,
                        'aspect_ratio': float(aspect_ratio),
                        'convexity': float(convexity)
                    }
                }
                
                shapes_detected.append(shape_data)
    
    # Ordenar por área (más grandes primero)
    shapes_detected.sort(key=lambda x: x['properties']['area'], reverse=True)
    
    return shapes_detected

def create_annotated_image(img, shapes_detected):
    """Crea una imagen con anotaciones visuales de las formas detectadas"""
    annotated_img = img.copy()
    
    for i, shape in enumerate(shapes_detected):
        bbox = shape['bbox']
        x, y, w, h = bbox['x'], bbox['y'], bbox['width'], bbox['height']
        
        # Dibujar bounding box verde
        cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        
        # Crear etiqueta
        label = f"{shape['id']}. {shape['shape']} | {shape['color']}"
        
        # Calcular tamaño del texto
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        
        # Posición del texto (arriba del bounding box)
        text_x = x
        text_y = max(y - 10, text_height + 10)
        
        # Dibujar fondo para el texto
        cv2.rectangle(annotated_img, 
                     (text_x, text_y - text_height - baseline), 
                     (text_x + text_width, text_y + baseline), 
                     (0, 255, 0), -1)
        
        # Dibujar texto
        cv2.putText(annotated_img, label, (text_x, text_y), 
                   font, font_scale, (0, 0, 0), thickness)
        
        # Dibujar punto central
        center = bbox['center']
        cv2.circle(annotated_img, (center['x'], center['y']), 5, (0, 0, 255), -1)
    
    return annotated_img

def detect_advanced_shapes(crop, original_img=None, global_coords=None):
    """Detección avanzada de formas con múltiples algoritmos y ubicación precisa"""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    
    # Preprocesamiento mejorado con múltiples técnicas
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Detección de bordes con múltiples métodos
    edges_canny = cv2.Canny(blur, 30, 100)  # Umbrales más sensibles
    edges_sobel = cv2.Sobel(blur, cv2.CV_64F, 1, 1, ksize=3)
    edges_sobel = np.uint8(np.absolute(edges_sobel))
    
    # Detección de bordes Laplacian para formas geométricas
    edges_laplacian = cv2.Laplacian(blur, cv2.CV_64F)
    edges_laplacian = np.uint8(np.absolute(edges_laplacian))
    
    # Combinar métodos con pesos optimizados para formas geométricas
    edges_combined = cv2.addWeighted(edges_canny, 0.5, edges_sobel, 0.3, 0)
    edges_combined = cv2.addWeighted(edges_combined, 0.8, edges_laplacian, 0.2, 0)
    
    # Morfología para mejorar contornos
    kernel = np.ones((3,3), np.uint8)
    edges_combined = cv2.morphologyEx(edges_combined, cv2.MORPH_CLOSE, kernel)
    
    # Detectar contornos con diferentes métodos
    contours, _ = cv2.findContours(edges_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return {
            'shapes': [],
            'total_shapes': 0,
            'geometric_shapes': 0
        }
    
    # Analizar todos los contornos significativos
    shapes_detected = []
    min_area = 100  # Área mínima para considerar una forma
    
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
            
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        
        # Métricas avanzadas de forma
        circularity = 4 * np.pi * area / (perimeter ** 2)
        
        # Aproximación poligonal con diferentes niveles de precisión
        epsilon1 = 0.01 * perimeter  # Más preciso
        epsilon2 = 0.02 * perimeter  # Medio
        epsilon3 = 0.05 * perimeter  # Menos preciso
        
        approx1 = cv2.approxPolyDP(contour, epsilon1, True)
        approx2 = cv2.approxPolyDP(contour, epsilon2, True)
        approx3 = cv2.approxPolyDP(contour, epsilon3, True)
        
        vertices1, vertices2, vertices3 = len(approx1), len(approx2), len(approx3)
        
        # Rectángulo delimitador
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h if h > 0 else 1
        
        # Análisis de convexidad
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0
        
        # Detección específica de cuadrados y rectángulos
        rect_analysis = analyze_rectangle_precision(contour, area, perimeter, aspect_ratio, vertices2)
        
        # Coordenadas globales si se proporcionan
        global_coords_info = {}
        if global_coords:
            global_x = global_coords['x'] + x
            global_y = global_coords['y'] + y
            global_coords_info = {
                'global_x': int(global_x),
                'global_y': int(global_y),
                'global_width': int(w),
                'global_height': int(h),
                'center_global': {
                    'x': int(global_x + w/2),
                    'y': int(global_y + h/2)
                }
            }
        
        # Clasificación avanzada de formas
        shape_info = classify_shape_advanced(
            circularity, vertices2, aspect_ratio, convexity, area, perimeter, rect_analysis
        )
        
        shape_data = {
            'id': i + 1,
            'shape': shape_info['name'],
            'confidence': shape_info['confidence'],
            'properties': {
                'area': float(area),
                'perimeter': float(perimeter),
                'circularity': float(circularity),
                'vertices': vertices2,
                'aspect_ratio': float(aspect_ratio),
                'convexity': float(convexity),
                'bounding_box': {
                    'x': int(x), 'y': int(y), 
                    'width': int(w), 'height': int(h),
                    'center': {'x': int(x + w/2), 'y': int(y + h/2)}
                },
                'rectangular_analysis': rect_analysis
            },
            'shape_details': shape_info['details'],
            'is_geometric': shape_info['name'] in ['cuadrado', 'rectángulo', 'círculo', 'triángulo', 'pentágono', 'hexágono']
        }
        
        # Agregar coordenadas globales si están disponibles
        if global_coords_info:
            shape_data['properties']['global_coordinates'] = global_coords_info
        
        shapes_detected.append(shape_data)
    
    # Ordenar por área (más grandes primero)
    shapes_detected.sort(key=lambda x: x['properties']['area'], reverse=True)
    
    return {
        'shapes': shapes_detected,
        'total_shapes': len(shapes_detected),
        'geometric_shapes': len([s for s in shapes_detected if s['is_geometric']]),
        'shape_summary': {
            'squares': len([s for s in shapes_detected if s['shape'] == 'cuadrado']),
            'rectangles': len([s for s in shapes_detected if s['shape'] == 'rectángulo']),
            'circles': len([s for s in shapes_detected if s['shape'] == 'círculo']),
            'triangles': len([s for s in shapes_detected if s['shape'] == 'triángulo']),
            'other': len([s for s in shapes_detected if s['shape'] not in ['cuadrado', 'rectángulo', 'círculo', 'triángulo']])
        }
    }

def analyze_rectangle_precision(contour, area, perimeter, aspect_ratio, vertices):
    """Análisis específico para detectar cuadrados y rectángulos con alta precisión"""
    
    # Detectar si es rectangular usando múltiples métodos
    rect_score = 0
    square_score = 0
    
    # Método 1: Análisis de vértices
    if vertices == 4:
        rect_score += 0.4
        square_score += 0.3
    
    # Método 2: Análisis de relación de aspecto
    if abs(aspect_ratio - 1) < 0.1:  # Casi cuadrado
        square_score += 0.3
        rect_score += 0.2
    elif 0.3 < aspect_ratio < 3.0:  # Rectángulo válido
        rect_score += 0.3
    
    # Método 3: Análisis de ángulos rectos
    if len(contour) >= 4:
        # Calcular ángulos entre lados consecutivos
        angles = []
        for i in range(len(contour)):
            p1 = contour[i][0]
            p2 = contour[(i + 1) % len(contour)][0]
            p3 = contour[(i + 2) % len(contour)][0]
            
            # Vector 1
            v1 = p1 - p2
            # Vector 2
            v2 = p3 - p2
            
            # Calcular ángulo
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle) * 180 / np.pi
            angles.append(angle)
        
        # Verificar ángulos rectos (90° ± 10°)
        right_angles = sum(1 for angle in angles if 80 <= angle <= 100)
        if right_angles >= 3:  # Al menos 3 ángulos rectos
            rect_score += 0.3
            if abs(aspect_ratio - 1) < 0.1:
                square_score += 0.2
    
    # Método 4: Análisis de área vs perímetro
    expected_rect_area = (perimeter / 4) ** 2 if abs(aspect_ratio - 1) < 0.1 else None
    if expected_rect_area:
        area_ratio = area / expected_rect_area if expected_rect_area > 0 else 0
        if 0.8 < area_ratio < 1.2:  # Área esperada para cuadrado
            square_score += 0.2
    
    return {
        'rectangular_score': min(rect_score, 1.0),
        'square_score': min(square_score, 1.0),
        'is_rectangle': rect_score > 0.6,
        'is_square': square_score > 0.6,
        'aspect_ratio': aspect_ratio,
        'vertices': vertices
    }

def classify_shape_advanced(circularity, vertices, aspect_ratio, convexity, area, perimeter, rect_analysis=None):
    """Clasificación avanzada de formas basada en múltiples métricas"""
    
    # Definir umbrales y pesos
    shapes = []
    
    # Círculo
    circle_score = circularity * 0.8 + (1 - abs(aspect_ratio - 1)) * 0.2
    if circularity > 0.85:
        shapes.append(('círculo', circle_score, f"Circularidad: {circularity:.3f}"))
    
    # Cuadrado - Usar análisis específico si está disponible
    if rect_analysis and rect_analysis['is_square']:
        square_score = rect_analysis['square_score']
        shapes.append(('cuadrado', square_score, f"Análisis rectangular: {square_score:.3f}, Ratio: {aspect_ratio:.3f}"))
    else:
        square_score = (1 - abs(aspect_ratio - 1)) * 0.6 + (vertices == 4) * 0.4
        if abs(aspect_ratio - 1) < 0.2 and vertices == 4:
            shapes.append(('cuadrado', square_score, f"Vértices: {vertices}, Ratio: {aspect_ratio:.3f}"))
    
    # Rectángulo - Usar análisis específico si está disponible
    if rect_analysis and rect_analysis['is_rectangle']:
        rect_score = rect_analysis['rectangular_score']
        shapes.append(('rectángulo', rect_score, f"Análisis rectangular: {rect_score:.3f}, Ratio: {aspect_ratio:.3f}"))
    else:
        rect_score = (vertices == 4) * 0.7 + convexity * 0.3
        if vertices == 4 and abs(aspect_ratio - 1) > 0.2:
            shapes.append(('rectángulo', rect_score, f"Vértices: {vertices}, Ratio: {aspect_ratio:.3f}"))
    
    # Triángulo
    triangle_score = (vertices == 3) * 0.8 + convexity * 0.2
    if vertices == 3:
        shapes.append(('triángulo', triangle_score, f"Vértices: {vertices}"))
    
    # Pentágono
    pentagon_score = (vertices == 5) * 0.8 + convexity * 0.2
    if vertices == 5:
        shapes.append(('pentágono', pentagon_score, f"Vértices: {vertices}"))
    
    # Hexágono
    hexagon_score = (vertices == 6) * 0.8 + convexity * 0.2
    if vertices == 6:
        shapes.append(('hexágono', hexagon_score, f"Vértices: {vertices}"))
    
    # Óvalo/Elipse
    ellipse_score = circularity * 0.6 + (1 - abs(aspect_ratio - 1)) * 0.4
    if 0.6 < circularity < 0.85 and vertices > 6:
        shapes.append(('óvalo', ellipse_score, f"Circularidad: {circularity:.3f}, Vértices: {vertices}"))
    
    # Forma irregular
    irregular_score = (1 - convexity) * 0.8 + (vertices > 8) * 0.2
    if convexity < 0.7 or vertices > 8:
        shapes.append(('irregular', irregular_score, f"Convexidad: {convexity:.3f}, Vértices: {vertices}"))
    
    # Seleccionar la forma con mayor puntuación
    if shapes:
        best_shape = max(shapes, key=lambda x: x[1])
        return {
            'name': best_shape[0],
            'confidence': min(best_shape[1], 1.0),
            'details': best_shape[2]
        }
    else:
        return {
            'name': 'indefinido',
            'confidence': 0.0,
            'details': f"No se pudo clasificar - Circularidad: {circularity:.3f}, Vértices: {vertices}"
        }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/uploads/<path:filename>')
def uploads(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/detectar', methods=['POST'])
def detectar():
    if model is None:
        return jsonify({'error': 'Modelo YOLO no cargado correctamente'}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    filename = secure_filename(file.filename)
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(path)

    try:
        results = model(path)
        logging.info(f"📸 Resultados del modelo: {results}")

        if not results or len(results[0].boxes) == 0:
            logging.warning("⚠️ No se detectó ningún objeto.")
            return jsonify({'error': 'No object detected'}), 400

        img = cv2.imread(path)
        detections = []
        fecha = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # Procesar todos los objetos detectados
        for i, box in enumerate(results[0].boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            confidence = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            
            # Extraer región del objeto
            crop = img[y1:y2, x1:x2]
            
            if crop.size == 0:
                continue
                
            # Análisis avanzado de formas y colores con coordenadas globales
            global_coords = {'x': x1, 'y': y1}
            shape_analysis = detect_advanced_shapes(crop, img, global_coords)
            color_analysis = compute_advanced_colors(crop)
            objeto = results[0].names[class_id]

            detection = {
                'id': i + 1,
                'objeto': objeto,
                'confidence_yolo': confidence,
                'formas': shape_analysis,
                'color': color_analysis,
                'bbox': {
                    'x1': int(x1), 'y1': int(y1),
                    'x2': int(x2), 'y2': int(y2),
                    'width': int(x2 - x1), 'height': int(y2 - y1),
                    'center': {'x': int((x1 + x2) / 2), 'y': int((y1 + y2) / 2)}
                },
                'fecha_hora': fecha,
                'imagen_url': path
            }
            
            detections.append(detection)

            # Guardar en base de datos
        try:
            conn = mysql.connector.connect(**DB_CONFIG)
            cur = conn.cursor()
            cur.execute("""
                    INSERT INTO detecciones (objeto, forma, color, fecha_hora, imagen_url, confidence, bbox) 
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                """, (
                    objeto, 
                    shape_analysis['shapes'][0]['shape'] if shape_analysis['shapes'] else 'indefinido', 
                    color_analysis['color_name'], 
                    fecha, 
                    path,
                    confidence,
                    json.dumps(detection['bbox'])
                ))
            conn.commit()
            cur.close()
            conn.close()
            logging.info(f"✅ Detección {i+1} guardada en base de datos.")
        except Exception as e:
            logging.error(f"❌ Error guardando detección {i+1} en base de datos: {e}")

        # Estadísticas generales mejoradas
        total_shapes = sum(len(d['formas']['shapes']) for d in detections)
        geometric_shapes = sum(d['formas']['geometric_shapes'] for d in detections)
        
        stats = {
            'total_objects': len(detections),
            'total_shapes': total_shapes,
            'geometric_shapes': geometric_shapes,
            'unique_objects': len(set(d['objeto'] for d in detections)),
            'unique_colors': len(set(d['color']['color_name'] for d in detections)),
            'avg_confidence': sum(d['confidence_yolo'] for d in detections) / len(detections) if detections else 0,
            'shape_breakdown': {
                'squares': sum(d['formas']['shape_summary']['squares'] for d in detections),
                'rectangles': sum(d['formas']['shape_summary']['rectangles'] for d in detections),
                'circles': sum(d['formas']['shape_summary']['circles'] for d in detections),
                'triangles': sum(d['formas']['shape_summary']['triangles'] for d in detections),
                'other': sum(d['formas']['shape_summary']['other'] for d in detections)
            }
        }

        return jsonify({
            'detections': detections,
            'statistics': stats,
            'image_info': {
                'filename': filename,
                'path': path,
                'timestamp': fecha,
                'image_size': {'width': img.shape[1], 'height': img.shape[0]}
            }
        })

    except Exception as e:
        logging.error(f"❌ Error en la detección: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/detectar_personas', methods=['POST'])
def detectar_personas():
    """Detecta personas en la imagen"""
    if model is None:
        return jsonify({'error': 'Modelo YOLO no cargado correctamente'}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    filename = secure_filename(file.filename)
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(path)

    try:
        img = cv2.imread(path)
        if img is None:
            return jsonify({'error': 'Could not load image'}), 400

        # Detectar personas
        people_detected = detect_people_in_image(img)
        
        if not people_detected:
            return jsonify({'error': 'No people detected'}), 400

        # Crear imagen anotada
        annotated_img = img.copy()
        for person in people_detected:
            bbox = person['bbox']
            x1, y1, x2, y2 = bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']
            
            # Dibujar bounding box azul para personas
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (255, 0, 0), 3)
            
            # Crear etiqueta
            label = f"Persona {person['id']} | {person['color_analysis']['color_name']}"
            
            # Dibujar texto
            cv2.putText(annotated_img, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Guardar imagen anotada
        annotated_filename = f"people_{filename}"
        annotated_path = os.path.join(app.config['UPLOAD_FOLDER'], annotated_filename)
        cv2.imwrite(annotated_path, annotated_img)
        
        fecha = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Estadísticas
        stats = {
            'total_people': len(people_detected),
            'avg_confidence': sum(p['confidence'] for p in people_detected) / len(people_detected),
            'colors_detected': len(set(p['color_analysis']['color_name'] for p in people_detected)),
            'avg_height': sum(p['estimated_height'] for p in people_detected) / len(people_detected),
            'avg_width': sum(p['estimated_width'] for p in people_detected) / len(people_detected)
        }

        return jsonify({
            'people': people_detected,
            'statistics': stats,
            'image_info': {
                'original_filename': filename,
                'original_path': path,
                'annotated_filename': annotated_filename,
                'annotated_path': annotated_path,
                'image_size': {'width': img.shape[1], 'height': img.shape[0]},
                'timestamp': fecha
            }
        })

    except Exception as e:
        logging.error(f"❌ Error en la detección de personas: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/procesar_video', methods=['POST'])
def procesar_video():
    """Procesa un video para detectar formas y personas"""
    if model is None:
        return jsonify({'error': 'Modelo YOLO no cargado correctamente'}), 500

    if 'video' not in request.files:
        return jsonify({'error': 'No video uploaded'}), 400
    file = request.files['video']
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    filename = secure_filename(file.filename)
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(path)

    try:
        # Abrir video
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return jsonify({'error': 'Could not open video'}), 400

        # Obtener información del video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0

        # Configurar video de salida
        output_filename = f"processed_{filename}"
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_results = []
        frame_count = 0
        max_frames = min(total_frames, 300)  # Procesar máximo 300 frames
        
        while frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Procesar frame cada 5 frames para eficiencia
            if frame_count % 5 == 0:
                result = process_video_frame(frame)
                frame_results.append({
                    'frame_number': frame_count,
                    'timestamp': frame_count / fps,
                    'shapes_count': len(result['shapes']),
                    'people_count': len(result['people']),
                    'total_detections': result['total_detections']
                })
                
                # Escribir frame anotado
                out.write(result['annotated_frame'])
            
            frame_count += 1

        cap.release()
        out.release()

        # Estadísticas del video
        total_shapes = sum(fr['shapes_count'] for fr in frame_results)
        total_people = sum(fr['people_count'] for fr in frame_results)
        
        stats = {
            'total_frames_processed': len(frame_results),
            'total_shapes_detected': total_shapes,
            'total_people_detected': total_people,
            'avg_shapes_per_frame': total_shapes / len(frame_results) if frame_results else 0,
            'avg_people_per_frame': total_people / len(frame_results) if frame_results else 0,
            'video_info': {
                'fps': fps,
                'total_frames': total_frames,
                'duration_seconds': duration,
                'resolution': f"{width}x{height}"
            }
        }

        fecha = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        return jsonify({
            'frame_results': frame_results,
            'statistics': stats,
            'video_info': {
                'original_filename': filename,
                'original_path': path,
                'processed_filename': output_filename,
                'processed_path': output_path,
                'timestamp': fecha
            }
        })

    except Exception as e:
        logging.error(f"❌ Error procesando video: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/detectar_formas_directas', methods=['POST'])
def detectar_formas_directas():
    """Detecta formas geométricas directamente en toda la imagen"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    filename = secure_filename(file.filename)
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(path)

    try:
        img = cv2.imread(path)
        if img is None:
            return jsonify({'error': 'Could not load image'}), 400

        # Detectar formas directamente en la imagen completa
        shapes_detected = detect_shapes_in_full_image(img)
        
        if not shapes_detected:
            return jsonify({'error': 'No geometric shapes detected'}), 400

        # Crear imagen anotada
        annotated_img = create_annotated_image(img, shapes_detected)
        
        # Guardar imagen anotada
        annotated_filename = f"annotated_{filename}"
        annotated_path = os.path.join(app.config['UPLOAD_FOLDER'], annotated_filename)
        cv2.imwrite(annotated_path, annotated_img)
        
        fecha = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Estadísticas
        stats = {
            'total_shapes': len(shapes_detected),
            'shapes_by_type': {
                'círculos': len([s for s in shapes_detected if s['shape'] == 'círculo']),
                'cuadrados': len([s for s in shapes_detected if s['shape'] == 'cuadrado']),
                'rectángulos': len([s for s in shapes_detected if s['shape'] == 'rectángulo']),
                'triángulos': len([s for s in shapes_detected if s['shape'] == 'triángulo']),
                'pentágonos': len([s for s in shapes_detected if s['shape'] == 'pentágono']),
                'hexágonos': len([s for s in shapes_detected if s['shape'] == 'hexágono'])
            },
            'colors_detected': len(set(s['color'] for s in shapes_detected)),
            'avg_confidence': sum(s['confidence'] for s in shapes_detected) / len(shapes_detected)
        }

        return jsonify({
            'shapes': shapes_detected,
            'statistics': stats,
            'image_info': {
                'original_filename': filename,
                'original_path': path,
                'annotated_filename': annotated_filename,
                'annotated_path': annotated_path,
                'image_size': {'width': img.shape[1], 'height': img.shape[0]},
                'timestamp': fecha
            }
        })

    except Exception as e:
        logging.error(f"❌ Error en la detección directa de formas: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/detectar_multiple', methods=['POST'])
def detectar_multiple():
    """Procesar múltiples imágenes simultáneamente"""
    if model is None:
        return jsonify({'error': 'Modelo YOLO no cargado correctamente'}), 500

    if 'images' not in request.files:
        return jsonify({'error': 'No images uploaded'}), 400
    
    files = request.files.getlist('images')
    if not files or len(files) == 0:
        return jsonify({'error': 'No images uploaded'}), 400

    # Validar archivos
    valid_files = []
    for file in files:
        if file.filename and allowed_file(file.filename):
            valid_files.append(file)
    
    if not valid_files:
        return jsonify({'error': 'No valid image files'}), 400

    results_batch = []
    fecha = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    try:
        for file_idx, file in enumerate(valid_files):
            filename = secure_filename(file.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_idx}_{filename}")
            file.save(path)
            
            try:
                # Procesar imagen individual
                results = model(path)
                
                if not results or len(results[0].boxes) == 0:
                    results_batch.append({
                        'filename': filename,
                        'path': path,
                        'error': 'No objects detected',
                        'detections': [],
                        'statistics': {'total_objects': 0, 'total_shapes': 0}
                    })
                    continue

                img = cv2.imread(path)
                detections = []

                # Procesar todos los objetos detectados
                for i, box in enumerate(results[0].boxes):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Extraer región del objeto
                    crop = img[y1:y2, x1:x2]
                    
                    if crop.size == 0:
                        continue
                        
                    # Análisis avanzado de formas y colores
                    global_coords = {'x': x1, 'y': y1}
                    shape_analysis = detect_advanced_shapes(crop, img, global_coords)
                    color_analysis = compute_advanced_colors(crop)
                    objeto = results[0].names[class_id]

                    detection = {
                        'id': i + 1,
                        'objeto': objeto,
                        'confidence_yolo': confidence,
                        'formas': shape_analysis,
                        'color': color_analysis,
                        'bbox': {
                            'x1': int(x1), 'y1': int(y1),
                            'x2': int(x2), 'y2': int(y2),
                            'width': int(x2 - x1), 'height': int(y2 - y1),
                            'center': {'x': int((x1 + x2) / 2), 'y': int((y1 + y2) / 2)}
                        }
                    }
                    
                    detections.append(detection)

                # Estadísticas por imagen
                total_shapes = sum(len(d['formas']['shapes']) for d in detections)
                geometric_shapes = sum(d['formas']['geometric_shapes'] for d in detections)
                
                stats = {
                    'total_objects': len(detections),
                    'total_shapes': total_shapes,
                    'geometric_shapes': geometric_shapes,
                    'unique_objects': len(set(d['objeto'] for d in detections)),
                    'unique_colors': len(set(d['color']['color_name'] for d in detections)),
                    'avg_confidence': sum(d['confidence_yolo'] for d in detections) / len(detections) if detections else 0,
                    'shape_breakdown': {
                        'squares': sum(d['formas']['shape_summary']['squares'] for d in detections),
                        'rectangles': sum(d['formas']['shape_summary']['rectangles'] for d in detections),
                        'circles': sum(d['formas']['shape_summary']['circles'] for d in detections),
                        'triangles': sum(d['formas']['shape_summary']['triangles'] for d in detections),
                        'other': sum(d['formas']['shape_summary']['other'] for d in detections)
                    }
                }

                results_batch.append({
                    'filename': filename,
                    'path': path,
                    'detections': detections,
                    'statistics': stats,
                    'image_info': {
                        'width': img.shape[1],
                        'height': img.shape[0],
                        'timestamp': fecha
                    }
                })
                
                logging.info(f"✅ Imagen {file_idx + 1}/{len(valid_files)} procesada: {filename}")

            except Exception as e:
                logging.error(f"❌ Error procesando imagen {filename}: {e}")
                results_batch.append({
                    'filename': filename,
                    'path': path,
                    'error': str(e),
                    'detections': [],
                    'statistics': {'total_objects': 0, 'total_shapes': 0}
                })

        # Estadísticas globales del lote
        total_images = len(results_batch)
        successful_images = len([r for r in results_batch if 'error' not in r])
        total_objects = sum(r['statistics']['total_objects'] for r in results_batch)
        total_shapes = sum(r['statistics']['total_shapes'] for r in results_batch)
        total_geometric = sum(r['statistics']['geometric_shapes'] for r in results_batch)

        global_stats = {
            'total_images': total_images,
            'successful_images': successful_images,
            'failed_images': total_images - successful_images,
            'total_objects': total_objects,
            'total_shapes': total_shapes,
            'total_geometric_shapes': total_geometric,
            'avg_objects_per_image': total_objects / successful_images if successful_images > 0 else 0,
            'avg_shapes_per_image': total_shapes / successful_images if successful_images > 0 else 0
        }

        return jsonify({
            'batch_results': results_batch,
            'global_statistics': global_stats,
            'timestamp': fecha
        })

    except Exception as e:
        logging.error(f"❌ Error en el procesamiento por lotes: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/ultimo')
def ultimo():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cur = conn.cursor(dictionary=True)
        cur.execute('SELECT * FROM detecciones ORDER BY id DESC LIMIT 1')
        row = cur.fetchone()
        cur.close()
        conn.close()
        return jsonify(row or {})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return 'ok', 200

if __name__ == '__main__':
    app.run(debug=True)
