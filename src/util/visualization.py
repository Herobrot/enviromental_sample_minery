#!/usr/bin/env python3
"""
Módulo de visualización para datos de sistemas fotovoltaicos

Este módulo proporciona funciones de visualización para:
- Datos procesados del DataPreprocessor
- Reportes de anomalías del AnomalyDetector

Utiliza matplotlib.pyplot y seaborn para crear gráficas individuales.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo
plt.style.use('default')
sns.set_palette("husl")

class DataVisualizer:
    """
    Clase para crear visualizaciones de datos de sistemas fotovoltaicos
    """
    
    def __init__(self, figsize=(12, 8), dpi=100):
        """
        Inicializa el visualizador
        
        Args:
            figsize (tuple): Tamaño de las figuras (ancho, alto)
            dpi (int): Resolución de las figuras
        """
        self.figsize = figsize
        self.dpi = dpi
        
        # Configurar estilo
        plt.rcParams['figure.figsize'] = figsize
        plt.rcParams['figure.dpi'] = dpi
        plt.rcParams['font.size'] = 10
        
    def plot_time_series(self, data, columns, title="Serie Temporal", 
                        xlabel="Fecha", ylabel="Valor", save_path=None):
        """
        Crea gráfica de serie temporal para múltiples columnas
        
        Args:
            data (pd.DataFrame): DataFrame con datos
            columns (list): Lista de columnas a graficar
            title (str): Título de la gráfica
            xlabel (str): Etiqueta del eje X
            ylabel (str): Etiqueta del eje Y
            save_path (str, optional): Ruta para guardar la gráfica
        """
        plt.figure(figsize=self.figsize)
        
        for column in columns:
            if column in data.columns:
                plt.plot(data['measured_on'], data[column], label=column, linewidth=1.5)
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_electrical_parameters(self, data, device_id=None, save_path=None):
        """
        Visualiza parámetros eléctricos por dispositivo
        
        Args:
            data (pd.DataFrame): DataFrame con datos eléctricos procesados
            device_id (int, optional): ID del dispositivo específico
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if device_id is not None:
            data = data[data['device'] == device_id].copy()
        
        # Identificar columnas eléctricas principales (sin rolling means y sin _iinv_)
        electrical_cols = [col for col in data.columns if any(x in col for x in 
                           ['dc_current', 'dc_voltage', 'ac_power']) and 
                           'rolling_mean' not in col and '_iinv_' not in col]
        
        if not electrical_cols:
            print("No se encontraron columnas eléctricas principales")
            return
        
        plt.figure(figsize=self.figsize)
        
        for col in electrical_cols:
            if col in data.columns:
                plt.plot(data['measured_on'], data[col], label=col, linewidth=1.5)
        
        device_text = f" - Dispositivo {device_id}" if device_id else ""
        plt.title(f"Parámetros Eléctricos Principales{device_text}", fontsize=14, fontweight='bold')
        plt.xlabel("Fecha", fontsize=12)
        plt.ylabel("Valor", fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_rolling_means_comparison(self, data, base_feature, device_id=None, save_path=None):
        """
        Compara valores originales con rolling means para una característica específica
        
        Args:
            data (pd.DataFrame): DataFrame con datos procesados
            base_feature (str): Característica base (ej: 'dc_current', 'dc_voltage')
            device_id (int, optional): ID del dispositivo específico
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if device_id is not None:
            data = data[data['device'] == device_id].copy()
        
        # Buscar columnas relacionadas
        related_cols = [col for col in data.columns if base_feature in col]
        
        if len(related_cols) < 2:
            print(f"No se encontraron suficientes columnas relacionadas con {base_feature}")
            return
        
        plt.figure(figsize=self.figsize)
        
        for col in related_cols:
            if col in data.columns:
                plt.plot(data['measured_on'], data[col], label=col, linewidth=1.5)
        
        device_text = f" - Dispositivo {device_id}" if device_id else ""
        plt.title(f"Comparación de {base_feature} con Rolling Means{device_text}", 
                 fontsize=14, fontweight='bold')
        plt.xlabel("Fecha", fontsize=12)
        plt.ylabel("Valor", fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_environmental_data(self, data, save_path=None):
        """
        Visualiza datos ambientales
        
        Args:
            data (pd.DataFrame): DataFrame con datos ambientales
            save_path (str, optional): Ruta para guardar la gráfica
        """
        # Columnas ambientales principales (sin rolling means)
        env_cols = ['ambient_temperature', 'wind_speed', 'wind_direction', 'poa_irradiance']
        available_cols = [col for col in env_cols if col in data.columns and 'rolling_mean' not in col]
        
        if not available_cols:
            print("No se encontraron columnas ambientales principales")
            return
        
        plt.figure(figsize=self.figsize)
        
        for col in available_cols:
            plt.plot(data['measured_on'], data[col], label=col, linewidth=1.5)
        
        plt.title("Datos Ambientales Principales", fontsize=14, fontweight='bold')
        plt.xlabel("Fecha", fontsize=12)
        plt.ylabel("Valor", fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_distribution(self, data, feature, save_path=None):
        """
        Visualiza la distribución de una característica específica
        
        Args:
            data (pd.DataFrame): DataFrame con datos
            feature (str): Nombre de la característica a visualizar
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if feature not in data.columns:
            print(f"La característica '{feature}' no se encuentra en los datos")
            return
        
        plt.figure(figsize=self.figsize)
        
        # Histograma con curva de densidad
        sns.histplot(data[feature], kde=True, bins=30)
        
        plt.title(f"Distribución de {feature}", fontsize=14, fontweight='bold')
        plt.xlabel(feature, fontsize=12)
        plt.ylabel("Frecuencia", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_correlation_matrix(self, data, save_path=None):
        """
        Visualiza matriz de correlación de características numéricas
        
        Args:
            data (pd.DataFrame): DataFrame con datos
            save_path (str, optional): Ruta para guardar la gráfica
        """
        # Seleccionar solo columnas numéricas, excluyendo columnas de tiempo y categorías
        exclude_cols = ['measured_on', 'device', 'hour', 'day', 'month', 'year', 
                       'day_of_week', 'day_of_year', 'week_of_year', 'is_weekend', 
                       'is_business_hour', 'is_night']
        
        numeric_data = data.select_dtypes(include=[np.number])
        numeric_data = numeric_data.drop(columns=[col for col in exclude_cols if col in numeric_data.columns])
        
        if len(numeric_data.columns) < 2:
            print("Se necesitan al menos 2 columnas numéricas para la matriz de correlación")
            return
        
        # Calcular correlación
        corr_matrix = numeric_data.corr()
        
        plt.figure(figsize=(max(12, len(corr_matrix.columns)*0.8), 
                           max(10, len(corr_matrix.columns)*0.6)))
        
        # Crear máscara para mostrar solo la mitad superior
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Heatmap de correlación
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5, cbar_kws={"shrink": .8},
                   fmt='.2f')
        
        plt.title("Matriz de Correlación", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_anomaly_scores(self, anomaly_scores, threshold=None, save_path=None):
        """
        Visualiza los scores de anomalía
        
        Args:
            anomaly_scores (np.array): Array con scores de anomalía
            threshold (float, optional): Umbral de anomalía
            save_path (str, optional): Ruta para guardar la gráfica
        """
        plt.figure(figsize=self.figsize)
        
        # Gráfica de línea de scores
        plt.plot(anomaly_scores, linewidth=1, alpha=0.7, color='blue', label='Scores de Anomalía')
        
        # Agregar umbral si se proporciona
        if threshold is not None:
            plt.axhline(y=threshold, color='red', linestyle='--', linewidth=2, 
                       label=f'Umbral ({threshold:.3f})')
        
        plt.title("Scores de Anomalía a lo Largo del Tiempo", fontsize=14, fontweight='bold')
        plt.xlabel("Índice de Registro", fontsize=12)
        plt.ylabel("Score de Anomalía", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_anomaly_distribution(self, anomaly_scores, threshold=None, save_path=None):
        """
        Visualiza la distribución de scores de anomalía
        
        Args:
            anomaly_scores (np.array): Array con scores de anomalía
            threshold (float, optional): Umbral de anomalía
            save_path (str, optional): Ruta para guardar la gráfica
        """
        plt.figure(figsize=self.figsize)
        
        # Histograma de scores
        plt.hist(anomaly_scores, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        
        # Agregar línea de umbral si se proporciona
        if threshold is not None:
            plt.axvline(x=threshold, color='red', linestyle='--', linewidth=2, 
                       label=f'Umbral ({threshold:.3f})')
        
        plt.title("Distribución de Scores de Anomalía", fontsize=14, fontweight='bold')
        plt.xlabel("Score de Anomalía", fontsize=12)
        plt.ylabel("Frecuencia", fontsize=12)
        
        if threshold is not None:
            plt.legend()
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_cluster_analysis(self, cluster_labels, anomaly_scores, save_path=None):
        """
        Visualiza el análisis de clusters
        
        Args:
            cluster_labels (np.array): Etiquetas de clusters
            anomaly_scores (np.array): Scores de anomalía
            save_path (str, optional): Ruta para guardar la gráfica
        """
        plt.figure(figsize=self.figsize)
        
        # Crear scatter plot de clusters vs scores
        unique_clusters = np.unique(cluster_labels)
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster in enumerate(unique_clusters):
            mask = cluster_labels == cluster
            plt.scatter(np.where(mask)[0], anomaly_scores[mask], 
                       c=[colors[i]], label=f'Cluster {cluster}', alpha=0.7, s=20)
        
        plt.title("Análisis de Clusters vs Scores de Anomalía", fontsize=14, fontweight='bold')
        plt.xlabel("Índice de Registro", fontsize=12)
        plt.ylabel("Score de Anomalía", fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_importance(self, feature_importance, top_n=15, save_path=None):
        """
        Visualiza la importancia de características
        
        Args:
            feature_importance (dict): Diccionario con importancia de características
            top_n (int): Número de características principales a mostrar
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if not feature_importance:
            print("No hay datos de importancia de características")
            return
        
        # Ordenar por importancia y tomar las top_n
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n]
        
        features, importance = zip(*top_features)
        
        plt.figure(figsize=(self.figsize[0], max(8, len(features)*0.4)))
        
        # Gráfica de barras horizontales
        bars = plt.barh(range(len(features)), importance, color=sns.color_palette("husl", len(features)))
        
        plt.yticks(range(len(features)), features)
        plt.title(f"Importancia de Características (Top {top_n})", fontsize=14, fontweight='bold')
        plt.xlabel("Importancia", fontsize=12)
        plt.ylabel("Características", fontsize=12)
        plt.grid(True, alpha=0.3, axis='x')
        
        # Agregar valores en las barras
        for i, (bar, imp) in enumerate(zip(bars, importance)):
            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                    f'{imp:.3f}', ha='left', va='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_anomaly_timeline(self, data, anomaly_predictions, save_path=None):
        """
        Visualiza la línea temporal de anomalías detectadas
        
        Args:
            data (pd.DataFrame): DataFrame con datos temporales
            anomaly_predictions (np.array): Array booleano de predicciones de anomalía
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if 'measured_on' not in data.columns:
            print("No se encontró la columna 'measured_on'")
            return
        
        plt.figure(figsize=self.figsize)
        
        # Crear máscara para anomalías
        anomaly_mask = anomaly_predictions == True
        normal_mask = anomaly_predictions == False
        
        # Graficar puntos normales y anomalías
        if np.any(normal_mask):
            plt.scatter(data.loc[normal_mask, 'measured_on'], 
                       range(np.sum(normal_mask)), 
                       c='blue', alpha=0.6, s=20, label='Normal')
        
        if np.any(anomaly_mask):
            plt.scatter(data.loc[anomaly_mask, 'measured_on'], 
                       range(np.sum(anomaly_mask)), 
                       c='red', alpha=0.8, s=30, label='Anomalía')
        
        plt.title("Línea Temporal de Anomalías Detectadas", fontsize=14, fontweight='bold')
        plt.xlabel("Fecha", fontsize=12)
        plt.ylabel("Índice de Registro", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_cluster_statistics(self, cluster_analysis, save_path=None):
        """
        Visualiza estadísticas de clusters
        
        Args:
            cluster_analysis (dict): Diccionario con análisis de clusters
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if 'cluster_stats' not in cluster_analysis:
            print("No se encontraron estadísticas de clusters")
            return
        
        cluster_stats = cluster_analysis['cluster_stats']
        
        # Preparar datos para visualización
        clusters = list(cluster_stats.keys())
        counts = [stats['count'] for stats in cluster_stats.values()]
        percentages = [stats['percentage'] for stats in cluster_stats.values()]
        mean_scores = [stats['mean_score'] for stats in cluster_stats.values()]
        
        # Gráfica 1: Distribución de clusters
        plt.figure(figsize=self.figsize)
        bars1 = plt.bar(clusters, counts, color=sns.color_palette("husl", len(clusters)))
        plt.title("Distribución de Registros por Cluster", fontsize=14, fontweight='bold')
        plt.xlabel("Cluster", fontsize=12)
        plt.ylabel("Número de Registros", fontsize=12)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Agregar valores en las barras
        for bar, count in zip(bars1, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(counts),
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            # Guardar con sufijo para la primera gráfica
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_distribution.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
        
        # Gráfica 2: Score promedio por cluster
        plt.figure(figsize=self.figsize)
        bars2 = plt.bar(clusters, mean_scores, color=sns.color_palette("Set2", len(clusters)))
        plt.title("Score Promedio de Anomalía por Cluster", fontsize=14, fontweight='bold')
        plt.xlabel("Cluster", fontsize=12)
        plt.ylabel("Score Promedio", fontsize=12)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Agregar valores en las barras
        for bar, score in zip(bars2, mean_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001*max(mean_scores),
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            # Guardar con sufijo para la segunda gráfica
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_scores.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_efficiency_analysis(self, data, save_path=None):
        """
        Visualiza análisis de eficiencia del sistema
        
        Args:
            data (pd.DataFrame): DataFrame con datos procesados
            save_path (str, optional): Ruta para guardar la gráfica
        """
        # Buscar columnas de eficiencia (excluyendo _iinv_)
        efficiency_cols = [col for col in data.columns if 'efficiency' in col.lower() and '_iinv_' not in col]
        
        if not efficiency_cols:
            print("No se encontraron columnas de eficiencia")
            return
        
        plt.figure(figsize=self.figsize)
        
        for col in efficiency_cols:
            if col in data.columns:
                plt.plot(data['measured_on'], data[col], label=col, linewidth=1.5)
        
        plt.title("Análisis de Eficiencia del Sistema", fontsize=14, fontweight='bold')
        plt.xlabel("Fecha", fontsize=12)
        plt.ylabel("Eficiencia", fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_daily_patterns(self, data, feature, save_path=None):
        """
        Visualiza patrones diarios de una característica
        
        Args:
            data (pd.DataFrame): DataFrame con datos
            feature (str): Nombre de la característica
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if feature not in data.columns or 'hour' not in data.columns:
            print(f"La característica '{feature}' o 'hour' no se encuentra en los datos")
            return
        
        plt.figure(figsize=self.figsize)
        
        # Agrupar por hora y calcular estadísticas
        hourly_stats = data.groupby('hour')[feature].agg(['mean', 'std']).reset_index()
        
        # Gráfica de línea con barras de error
        plt.errorbar(hourly_stats['hour'], hourly_stats['mean'], 
                    yerr=hourly_stats['std'], fmt='o-', linewidth=2, 
                    markersize=6, capsize=5, capthick=2)
        
        plt.title(f"Patrón Diario de {feature}", fontsize=14, fontweight='bold')
        plt.xlabel("Hora del Día", fontsize=12)
        plt.ylabel(f"Valor Promedio de {feature}", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(range(0, 24, 2))
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_temporal_features(self, data, save_path=None):
        """
        Visualiza características temporales del dataset
        
        Args:
            data (pd.DataFrame): DataFrame con datos procesados
            save_path (str, optional): Ruta para guardar la gráfica
        """
        temporal_cols = ['day', 'month', 'year', 'day_of_week', 'day_of_year', 'week_of_year']
        available_cols = [col for col in temporal_cols if col in data.columns]
        
        if not available_cols:
            print("No se encontraron columnas temporales")
            return
        
        # Crear gráfica individual para cada característica temporal
        for i, col in enumerate(available_cols):
            plt.figure(figsize=self.figsize)
            
            # Histograma de la característica temporal
            plt.hist(data[col], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            plt.title(f"Distribución de {col}", fontsize=14, fontweight='bold')
            plt.xlabel(col, fontsize=12)
            plt.ylabel("Frecuencia", fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                # Guardar con sufijo para cada característica
                base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
                plt.savefig(f"{base_path}_{col}.png", dpi=self.dpi, bbox_inches='tight')
            
            plt.show()
    
    def plot_categorical_features(self, data, save_path=None):
        """
        Visualiza características categóricas del dataset
        
        Args:
            data (pd.DataFrame): DataFrame con datos procesados
            save_path (str, optional): Ruta para guardar la gráfica
        """
        categorical_cols = ['is_weekend', 'is_business_hour', 'is_night']
        available_cols = [col for col in categorical_cols if col in data.columns]
        
        if not available_cols:
            print("No se encontraron columnas categóricas")
            return
        
        # Crear gráfica individual para cada característica categórica
        for i, col in enumerate(available_cols):
            plt.figure(figsize=self.figsize)
            
            # Contar valores
            value_counts = data[col].value_counts()
            
            # Gráfica de barras
            bars = plt.bar(value_counts.index, value_counts.values, 
                          color=sns.color_palette("husl", len(value_counts)))
            
            plt.title(f"Distribución de {col}", fontsize=14, fontweight='bold')
            plt.xlabel(col, fontsize=12)
            plt.ylabel("Frecuencia", fontsize=12)
            plt.grid(True, alpha=0.3, axis='y')
            
            # Agregar valores en las barras
            for bar, count in zip(bars, value_counts.values):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(value_counts.values),
                       str(count), ha='center', va='bottom', fontweight='bold')
            
            plt.tight_layout()
            
            if save_path:
                # Guardar con sufijo para cada característica
                base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
                plt.savefig(f"{base_path}_{col}.png", dpi=self.dpi, bbox_inches='tight')
            
            plt.show()
    
    def plot_olap_cube_heatmap(self, cube_data, metric_name, aggregation_type='mean', 
                              title=None, save_path=None):
        """
        Visualiza un cubo OLAP como heatmap
        
        Args:
            cube_data (pd.DataFrame): Datos del cubo OLAP (matriz pivotada)
            metric_name (str): Nombre de la métrica a visualizar
            aggregation_type (str): Tipo de agregación ('mean', 'std', 'min', 'max')
            title (str, optional): Título personalizado
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if cube_data.empty:
            print("Los datos del cubo están vacíos")
            return
        
        plt.figure(figsize=(max(12, len(cube_data.columns)*0.8), 
                           max(10, len(cube_data.index)*0.6)))
        
        # Crear heatmap
        sns.heatmap(cube_data, annot=True, cmap='YlOrRd', fmt='.2f', 
                   linewidths=0.5, cbar_kws={"shrink": .8})
        
        if title is None:
            title = f"Cubo OLAP - {metric_name} ({aggregation_type})"
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel("Dispositivos", fontsize=12)
        plt.ylabel("Dimensión Temporal", fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_olap_cube_line_chart(self, cube_data, metric_name, aggregation_type='mean',
                                 title=None, save_path=None):
        """
        Visualiza un cubo OLAP como gráfica de líneas
        
        Args:
            cube_data (pd.DataFrame): Datos del cubo OLAP (matriz pivotada)
            metric_name (str): Nombre de la métrica a visualizar
            aggregation_type (str): Tipo de agregación ('mean', 'std', 'min', 'max')
            title (str, optional): Título personalizado
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if cube_data.empty:
            print("Los datos del cubo están vacíos")
            return
        
        plt.figure(figsize=self.figsize)
        
        # Graficar línea para cada dispositivo
        for device in cube_data.columns:
            plt.plot(cube_data.index, cube_data[device], 
                    marker='o', linewidth=2, markersize=6, label=f'Dispositivo {device}')
        
        if title is None:
            title = f"Evolución Temporal - {metric_name} ({aggregation_type})"
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel("Dimensión Temporal", fontsize=12)
        plt.ylabel(f"{metric_name} ({aggregation_type})", fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_olap_cube_bar_chart(self, cube_data, metric_name, aggregation_type='mean',
                                title=None, save_path=None):
        """
        Visualiza un cubo OLAP como gráfica de barras
        
        Args:
            cube_data (pd.DataFrame): Datos del cubo OLAP (matriz pivotada)
            metric_name (str): Nombre de la métrica a visualizar
            aggregation_type (str): Tipo de agregación ('mean', 'std', 'min', 'max')
            title (str, optional): Título personalizado
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if cube_data.empty:
            print("Los datos del cubo están vacíos")
            return
        
        # Calcular promedio por dispositivo
        device_avg = cube_data.mean()
        
        plt.figure(figsize=self.figsize)
        
        # Gráfica de barras
        bars = plt.bar(device_avg.index, device_avg.values, 
                      color=sns.color_palette("husl", len(device_avg)))
        
        if title is None:
            title = f"Promedio por Dispositivo - {metric_name} ({aggregation_type})"
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel("Dispositivos", fontsize=12)
        plt.ylabel(f"{metric_name} ({aggregation_type})", fontsize=12)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Agregar valores en las barras
        for bar, value in zip(bars, device_avg.values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(device_avg.values),
                    f'{value:.2f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_olap_cube_comparison(self, cube_data, metric_name, save_path=None):
        """
        Visualiza comparación de diferentes agregaciones para una métrica
        
        Args:
            cube_data (dict): Diccionario con diferentes agregaciones del cubo
            metric_name (str): Nombre de la métrica
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if not cube_data or 'mean' not in cube_data:
            print("No se encontraron datos de agregación para comparar")
            return
        
        # Crear gráfica individual para cada tipo de agregación
        aggregation_types = ['mean', 'std', 'min', 'max']
        available_types = [agg for agg in aggregation_types if agg in cube_data]
        
        if len(available_types) < 2:
            print("Se necesitan al menos 2 tipos de agregación para comparar")
            return
        
        for agg_type in available_types:
            plt.figure(figsize=self.figsize)
            
            # Heatmap para cada agregación
            sns.heatmap(cube_data[agg_type], annot=True, cmap='YlOrRd', fmt='.2f', 
                       linewidths=0.5, cbar_kws={"shrink": .8})
            plt.title(f"{metric_name} - {agg_type.upper()}", fontsize=14, fontweight='bold')
            plt.xlabel("Dispositivos", fontsize=12)
            plt.ylabel("Dimensión Temporal", fontsize=12)
            plt.tight_layout()
            
            if save_path:
                # Guardar con sufijo para cada agregación
                base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
                plt.savefig(f"{base_path}_{agg_type}.png", dpi=self.dpi, bbox_inches='tight')
            
            plt.show()
    
    def plot_environmental_cube_analysis(self, cube_data, metric_name, environmental_bins, save_path=None):
        """
        Visualiza análisis del cubo ambiental-rendimiento
        
        Args:
            cube_data (pd.DataFrame): Datos del cubo ambiental (matriz pivotada)
            metric_name (str): Nombre de la métrica
            environmental_bins (list): Lista de bins ambientales
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if cube_data.empty:
            print("Los datos del cubo ambiental están vacíos")
            return
        
        plt.figure(figsize=self.figsize)
        
        # Gráfica de barras agrupadas por condición ambiental
        x = np.arange(len(cube_data.columns))
        width = 0.15
        
        for i, condition in enumerate(cube_data.index):
            if condition in environmental_bins:
                plt.bar(x + i*width, cube_data.loc[condition], width, 
                       label=condition, alpha=0.8)
        
        plt.title(f"Rendimiento por Condiciones Ambientales - {metric_name}", 
                 fontsize=14, fontweight='bold')
        plt.xlabel("Dispositivos", fontsize=12)
        plt.ylabel(f"{metric_name}", fontsize=12)
        plt.xticks(x + width * (len(cube_data.index) - 1) / 2, cube_data.columns)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_olap_cube_summary(self, cube_summary, save_path=None):
        """
        Visualiza resumen de todos los cubos OLAP generados
        
        Args:
            cube_summary (dict): Resumen de los cubos OLAP
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if not cube_summary:
            print("No hay resumen de cubos para visualizar")
            return
        
        # Preparar datos para visualización
        cube_names = list(cube_summary.keys())
        total_cells = [cube_summary[name]['total_cells'] for name in cube_names]
        num_metrics = [len(cube_summary[name]['metrics']) for name in cube_names]
        
        # Gráfica 1: Celdas totales por cubo
        plt.figure(figsize=self.figsize)
        bars1 = plt.bar(cube_names, total_cells, color=sns.color_palette("husl", len(cube_names)))
        plt.title("Celdas Totales por Cubo OLAP", fontsize=14, fontweight='bold')
        plt.xlabel("Cubos", fontsize=12)
        plt.ylabel("Número de Celdas", fontsize=12)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Agregar valores en las barras
        for bar, count in zip(bars1, total_cells):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(total_cells),
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            # Guardar con sufijo para la primera gráfica
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_total_cells.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
        
        # Gráfica 2: Número de métricas por cubo
        plt.figure(figsize=self.figsize)
        bars2 = plt.bar(cube_names, num_metrics, color=sns.color_palette("Set2", len(cube_names)))
        plt.title("Número de Métricas por Cubo OLAP", fontsize=14, fontweight='bold')
        plt.xlabel("Cubos", fontsize=12)
        plt.ylabel("Número de Métricas", fontsize=12)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Agregar valores en las barras
        for bar, count in zip(bars2, num_metrics):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(num_metrics),
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            # Guardar con sufijo para la segunda gráfica
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_num_metrics.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()

    def plot_anomaly_detection_results(self, anomaly_detector, data, save_dir=None):
        """
        Crea visualizaciones para resultados de detección de anomalías
        
        Args:
            anomaly_detector: Instancia entrenada de AnomalyDetector
            data (pd.DataFrame): DataFrame con datos
            save_dir (str, optional): Directorio para guardar las gráficas
        """
        # 1. Scores de anomalía
        scores = anomaly_detector.predict_scores(data)
        save_path = f"{save_dir}/anomaly_scores.png" if save_dir else None
        self.plot_anomaly_scores(scores, anomaly_detector.anomaly_threshold_, save_path)
        
        # 2. Distribución de scores
        save_path = f"{save_dir}/anomaly_distribution.png" if save_dir else None
        self.plot_anomaly_distribution(scores, anomaly_detector.anomaly_threshold_, save_path)
        
        # 3. Análisis de clusters
        if hasattr(anomaly_detector, 'labels_'):
            save_path = f"{save_dir}/cluster_analysis.png" if save_dir else None
            self.plot_cluster_analysis(anomaly_detector.labels_, scores, save_path)
        
        # 4. Importancia de características
        feature_importance = anomaly_detector.get_feature_importance(data)
        save_path = f"{save_dir}/feature_importance.png" if save_dir else None
        self.plot_feature_importance(feature_importance, save_path=save_path)
        
        # 5. Línea temporal de anomalías
        predictions = anomaly_detector.predict(data)
        save_path = f"{save_dir}/anomaly_timeline.png" if save_dir else None
        self.plot_anomaly_timeline(data, predictions, save_path)
        
        # 6. Estadísticas de clusters
        cluster_analysis = anomaly_detector.get_cluster_analysis()
        save_path = f"{save_dir}/cluster_statistics.png" if save_dir else None
        self.plot_cluster_statistics(cluster_analysis, save_path)

    def plot_olap_cubes_comprehensive(self, cube_generator, save_dir=None):
        """
        Crea visualizaciones completas para todos los cubos OLAP generados
        
        Args:
            cube_generator: Instancia de OLAPCubeGenerator con cubos generados
            save_dir (str, optional): Directorio para guardar las gráficas
        """
        if not hasattr(cube_generator, 'cubes') or not cube_generator.cubes:
            print("No hay cubos OLAP generados para visualizar")
            return
        
        # 1. Resumen general de cubos
        cube_summary = cube_generator.get_cube_summary()
        save_path = f"{save_dir}/olap_cubes_summary.png" if save_dir else None
        self.plot_olap_cube_summary(cube_summary, save_path)
        
        # 2. Visualizar cubo temporal-dispositivo
        if 'temporal_device' in cube_generator.cubes:
            temporal_cube = cube_generator.cubes['temporal_device']
            
            for metric in temporal_cube['metrics']:
                if metric in temporal_cube['data']:
                    metric_data = temporal_cube['data'][metric]
                    
                    # Heatmap
                    save_path = f"{save_dir}/temporal_device_{metric}_heatmap.png" if save_dir else None
                    self.plot_olap_cube_heatmap(metric_data['mean'], metric, 'mean', save_path=save_path)
                    
                    # Gráfica de líneas
                    save_path = f"{save_dir}/temporal_device_{metric}_line.png" if save_dir else None
                    self.plot_olap_cube_line_chart(metric_data['mean'], metric, 'mean', save_path=save_path)
                    
                    # Gráfica de barras
                    save_path = f"{save_dir}/temporal_device_{metric}_bar.png" if save_dir else None
                    self.plot_olap_cube_bar_chart(metric_data['mean'], metric, 'mean', save_path=save_path)
                    
                    # Comparación de agregaciones
                    save_path = f"{save_dir}/temporal_device_{metric}_comparison.png" if save_dir else None
                    self.plot_olap_cube_comparison(metric_data, metric, save_path=save_path)
        
        # 3. Visualizar cubo ambiental-rendimiento
        if 'environmental_performance' in cube_generator.cubes:
            env_cube = cube_generator.cubes['environmental_performance']
            
            for metric in env_cube['metrics']:
                if metric in env_cube['data']:
                    metric_data = env_cube['data'][metric]
                    
                    # Heatmap
                    save_path = f"{save_dir}/environmental_{metric}_heatmap.png" if save_dir else None
                    self.plot_olap_cube_heatmap(metric_data['mean'], metric, 'mean', save_path=save_path)
                    
                    # Análisis ambiental
                    environmental_bins = env_cube['summary']['environmental_bins']
                    save_path = f"{save_dir}/environmental_{metric}_analysis.png" if save_dir else None
                    self.plot_environmental_cube_analysis(metric_data['mean'], metric, environmental_bins, save_path=save_path)

    def plot_olap_cube_metric_analysis(self, cube_generator, metric_name, save_dir=None):
        """
        Crea análisis específico para una métrica en todos los cubos
        
        Args:
            cube_generator: Instancia de OLAPCubeGenerator
            metric_name (str): Nombre de la métrica a analizar
            save_dir (str, optional): Directorio para guardar las gráficas
        """
        if not hasattr(cube_generator, 'cubes') or not cube_generator.cubes:
            print("No hay cubos OLAP generados para visualizar")
            return
        
        # Analizar la métrica en el cubo temporal-dispositivo
        if 'temporal_device' in cube_generator.cubes:
            temporal_cube = cube_generator.cubes['temporal_device']
            if metric_name in temporal_cube['data']:
                metric_data = temporal_cube['data'][metric_name]
                
                # Heatmap principal
                save_path = f"{save_dir}/{metric_name}_temporal_heatmap.png" if save_dir else None
                self.plot_olap_cube_heatmap(metric_data['mean'], metric_name, 'mean', 
                                        title=f"Análisis Temporal de {metric_name}", save_path=save_path)
                
                # Evolución temporal
                save_path = f"{save_dir}/{metric_name}_temporal_evolution.png" if save_dir else None
                self.plot_olap_cube_line_chart(metric_data['mean'], metric_name, 'mean',
                                           title=f"Evolución Temporal de {metric_name}", save_path=save_path)
        
        # Analizar la métrica en el cubo ambiental
        if 'environmental_performance' in cube_generator.cubes:
            env_cube = cube_generator.cubes['environmental_performance']
            if metric_name in env_cube['data']:
                metric_data = env_cube['data'][metric_name]
                
                # Análisis ambiental
                environmental_bins = env_cube['summary']['environmental_bins']
                save_path = f"{save_dir}/{metric_name}_environmental_analysis.png" if save_dir else None
                self.plot_environmental_cube_analysis(metric_data['mean'], metric_name, 
                                                  environmental_bins, save_path=save_path)

    def plot_olap_cube_device_comparison(self, cube_generator, device_ids, save_dir=None):
        """
        Compara el rendimiento de dispositivos específicos
        
        Args:
            cube_generator: Instancia de OLAPCubeGenerator
            device_ids (list): Lista de IDs de dispositivos a comparar
            save_dir (str, optional): Directorio para guardar las gráficas
        """
        if not hasattr(cube_generator, 'cubes') or not cube_generator.cubes:
            print("No hay cubos OLAP generados para visualizar")
            return
        
        # Comparar dispositivos en el cubo temporal
        if 'temporal_device' in cube_generator.cubes:
            temporal_cube = cube_generator.cubes['temporal_device']
            
            for metric in temporal_cube['metrics']:
                if metric in temporal_cube['data']:
                    metric_data = temporal_cube['data'][metric]['mean']
                    
                    # Filtrar solo los dispositivos especificados
                    available_devices = [d for d in device_ids if d in metric_data.columns]
                    if available_devices:
                        filtered_data = metric_data[available_devices]
                        
                        # Gráfica de comparación
                        plt.figure(figsize=self.figsize)
                        
                        for device in available_devices:
                            plt.plot(filtered_data.index, filtered_data[device], 
                                    marker='o', linewidth=2, markersize=6, label=f'Dispositivo {device}')
                        
                        plt.title(f"Comparación de Dispositivos - {metric}", fontsize=14, fontweight='bold')
                        plt.xlabel("Dimensión Temporal", fontsize=12)
                        plt.ylabel(f"{metric}", fontsize=12)
                        plt.legend()
                        plt.grid(True, alpha=0.3)
                        plt.tight_layout()
                        
                        save_path = f"{save_dir}/device_comparison_{metric}.png" if save_dir else None
                        if save_path:
                            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
                        
                        plt.show()

    def plot_anomaly_detection_with_olap_features(self, anomaly_detector, data, cube_generator=None, save_dir=None):
        """
        Visualiza resultados de detección de anomalías con características de cubos OLAP
        
        Args:
            anomaly_detector: Instancia entrenada de AnomalyDetector
            data (pd.DataFrame): DataFrame con datos
            cube_generator: Instancia de OLAPCubeGenerator (opcional)
            save_dir (str, optional): Directorio para guardar las gráficas
        """
        if not anomaly_detector.is_fitted:
            print("❌ El detector de anomalías debe estar entrenado")
            return
        
        print("📊 Generando visualizaciones de anomalías con características OLAP...")
        
        # 1. Scores de anomalía con características OLAP
        scores = anomaly_detector.predict_scores(data)
        save_path = f"{save_dir}/olap_anomaly_scores.png" if save_dir else None
        self.plot_anomaly_scores(scores, anomaly_detector.anomaly_threshold_, save_path)
        
        # 2. Distribución de scores
        save_path = f"{save_dir}/olap_anomaly_distribution.png" if save_dir else None
        self.plot_anomaly_distribution(scores, anomaly_detector.anomaly_threshold_, save_path)
        
        # 3. Análisis temporal de anomalías
        predictions = anomaly_detector.predict(data)
        save_path = f"{save_dir}/olap_anomaly_timeline.png" if save_dir else None
        self.plot_anomaly_timeline(data, predictions, save_path)
        
        # 4. Importancia de características OLAP
        feature_importance = anomaly_detector.get_feature_importance(data)
        save_path = f"{save_dir}/olap_feature_importance.png" if save_dir else None
        self.plot_feature_importance(feature_importance, save_path=save_path)
        
        # 5. Análisis de clusters (si es K-Means)
        if anomaly_detector.method == 'kmeans' and hasattr(anomaly_detector, 'labels_'):
            save_path = f"{save_dir}/olap_cluster_analysis.png" if save_dir else None
            self.plot_cluster_analysis(anomaly_detector.labels_, scores, save_path)
            
            # Estadísticas de clusters
            cluster_analysis = anomaly_detector.get_cluster_analysis()
            save_path = f"{save_dir}/olap_cluster_statistics.png" if save_dir else None
            self.plot_cluster_statistics(cluster_analysis, save_path)
        
        # 6. Análisis por dispositivo
        if 'device' in data.columns:
            save_path = f"{save_dir}/olap_device_anomaly_analysis.png" if save_dir else None
            self.plot_device_anomaly_analysis(data, predictions, scores, save_path)
        
        # 7. Características OLAP con anomalías marcadas
        save_path = f"{save_dir}/olap_features_with_anomalies.png" if save_dir else None
        self.plot_olap_features_with_anomalies(data, predictions, save_path)
        
        print("✅ Visualizaciones de anomalías OLAP completadas")

    def plot_device_anomaly_analysis(self, data, predictions, scores, save_path=None):
        """
        Analiza anomalías por dispositivo
        
        Args:
            data (pd.DataFrame): DataFrame con datos
            predictions (np.array): Predicciones de anomalías
            scores (np.array): Scores de anomalía
            save_path (str, optional): Ruta para guardar la gráfica
        """
        if 'device' not in data.columns:
            return
        
        # Crear DataFrame con análisis por dispositivo
        device_analysis = data[['device']].copy()
        device_analysis['anomaly'] = predictions
        device_analysis['score'] = scores
        
        # Agrupar por dispositivo
        device_stats = device_analysis.groupby('device').agg({
            'anomaly': ['count', 'sum', 'mean'],
            'score': ['mean', 'std', 'min', 'max']
        }).round(4)
        
        # Flatten column names
        device_stats.columns = ['_'.join(col).strip() for col in device_stats.columns]
        device_stats = device_stats.reset_index()
        
        # Gráfica 1: Tasa de anomalías por dispositivo
        plt.figure(figsize=self.figsize)
        plt.bar(device_stats['device'], device_stats['anomaly_mean'])
        plt.title('Tasa de Anomalías por Dispositivo', fontsize=14, fontweight='bold')
        plt.xlabel('Dispositivo', fontsize=12)
        plt.ylabel('Tasa de Anomalías', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_anomaly_rate.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
        
        # Gráfica 2: Número total de anomalías por dispositivo
        plt.figure(figsize=self.figsize)
        plt.bar(device_stats['device'], device_stats['anomaly_sum'])
        plt.title('Número Total de Anomalías por Dispositivo', fontsize=14, fontweight='bold')
        plt.xlabel('Dispositivo', fontsize=12)
        plt.ylabel('Número de Anomalías', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_total_anomalies.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
        
        # Gráfica 3: Score promedio por dispositivo
        plt.figure(figsize=self.figsize)
        plt.bar(device_stats['device'], device_stats['score_mean'])
        plt.title('Score Promedio de Anomalía por Dispositivo', fontsize=14, fontweight='bold')
        plt.xlabel('Dispositivo', fontsize=12)
        plt.ylabel('Score Promedio', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_avg_score.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
        
        # Gráfica 4: Variabilidad de scores por dispositivo
        plt.figure(figsize=self.figsize)
        plt.bar(device_stats['device'], device_stats['score_std'])
        plt.title('Variabilidad de Scores por Dispositivo', fontsize=14, fontweight='bold')
        plt.xlabel('Dispositivo', fontsize=12)
        plt.ylabel('Desviación Estándar', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_score_std.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()

    def plot_olap_features_with_anomalies(self, data, predictions, save_path=None):
        """
        Visualiza características OLAP con anomalías marcadas
        
        Args:
            data (pd.DataFrame): DataFrame con datos
            predictions (np.array): Predicciones de anomalías
            save_path (str, optional): Ruta para guardar la gráfica
        """
        # Identificar características OLAP
        olap_features = [
            'conversion_efficiency', 'dc_stability', 'temp_current_impact',
            'dc_power_calculated', 'capacity_factor'
        ]
        
        available_features = [f for f in olap_features if f in data.columns]
        
        if not available_features:
            print("⚠️  No se encontraron características OLAP para visualizar")
            return
        
        # Crear DataFrame con características y anomalías
        plot_data = data[available_features].copy()
        plot_data['anomaly'] = predictions
        
        # Separar datos normales y anomalías
        normal_data = plot_data[plot_data['anomaly'] == 0]
        anomaly_data = plot_data[plot_data['anomaly'] == 1]
        
        # Crear gráfica individual para cada característica
        for feature in available_features:
            plt.figure(figsize=self.figsize)
            
            # Histograma con anomalías marcadas
            plt.hist(normal_data[feature], bins=30, alpha=0.7, 
                   label='Normal', color='blue', density=True)
            plt.hist(anomaly_data[feature], bins=30, alpha=0.7, 
                   label='Anomalía', color='red', density=True)
            plt.title(f'Distribución de {feature}', fontsize=14, fontweight='bold')
            plt.xlabel(feature, fontsize=12)
            plt.ylabel('Densidad', fontsize=12)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
                plt.savefig(f"{base_path}_{feature}.png", dpi=self.dpi, bbox_inches='tight')
            
            plt.show()

    def plot_anomaly_temporal_analysis(self, data, predictions, scores, save_path=None):
        """
        Analiza patrones temporales de anomalías
        
        Args:
            data (pd.DataFrame): DataFrame con datos
            predictions (np.array): Predicciones de anomalías
            scores (np.array): Scores de anomalía
            save_path (str, optional): Ruta para guardar la gráfica
        """
        # Crear DataFrame con análisis temporal
        temporal_data = data.copy()
        temporal_data['anomaly'] = predictions
        temporal_data['score'] = scores
        
        # Agregar características temporales si no existen
        if 'hour' not in temporal_data.columns and 'measured_on' in temporal_data.columns:
            temporal_data['hour'] = temporal_data['measured_on'].dt.hour
        if 'day_of_week' not in temporal_data.columns and 'measured_on' in temporal_data.columns:
            temporal_data['day_of_week'] = temporal_data['measured_on'].dt.dayofweek
        
        # Gráfica 1: Anomalías por hora del día
        if 'hour' in temporal_data.columns:
            plt.figure(figsize=self.figsize)
            hourly_anomalies = temporal_data.groupby('hour')['anomaly'].mean()
            plt.bar(hourly_anomalies.index, hourly_anomalies.values)
            plt.title('Tasa de Anomalías por Hora del Día', fontsize=14, fontweight='bold')
            plt.xlabel('Hora', fontsize=12)
            plt.ylabel('Tasa de Anomalías', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
                plt.savefig(f"{base_path}_hourly_anomalies.png", dpi=self.dpi, bbox_inches='tight')
            
            plt.show()
        
        # Gráfica 2: Anomalías por día de la semana
        if 'day_of_week' in temporal_data.columns:
            plt.figure(figsize=self.figsize)
            daily_anomalies = temporal_data.groupby('day_of_week')['anomaly'].mean()
            day_names = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
            plt.bar(range(len(daily_anomalies)), daily_anomalies.values)
            plt.title('Tasa de Anomalías por Día de la Semana', fontsize=14, fontweight='bold')
            plt.xlabel('Día de la Semana', fontsize=12)
            plt.ylabel('Tasa de Anomalías', fontsize=12)
            plt.xticks(range(len(day_names)), day_names)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
                plt.savefig(f"{base_path}_daily_anomalies.png", dpi=self.dpi, bbox_inches='tight')
            
            plt.show()
        
        # Gráfica 3: Scores promedio por hora
        if 'hour' in temporal_data.columns:
            plt.figure(figsize=self.figsize)
            hourly_scores = temporal_data.groupby('hour')['score'].mean()
            plt.plot(hourly_scores.index, hourly_scores.values, marker='o')
            plt.title('Score Promedio de Anomalía por Hora', fontsize=14, fontweight='bold')
            plt.xlabel('Hora', fontsize=12)
            plt.ylabel('Score Promedio', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
                plt.savefig(f"{base_path}_hourly_scores.png", dpi=self.dpi, bbox_inches='tight')
            
            plt.show()
        
        # Gráfica 4: Evolución temporal de anomalías
        if 'measured_on' in temporal_data.columns:
            plt.figure(figsize=self.figsize)
            # Resample a frecuencia horaria para suavizar
            temporal_data.set_index('measured_on', inplace=True)
            hourly_evolution = temporal_data['anomaly'].resample('H').mean()
            plt.plot(hourly_evolution.index, hourly_evolution.values)
            plt.title('Evolución Temporal de Anomalías (Hora)', fontsize=14, fontweight='bold')
            plt.xlabel('Fecha', fontsize=12)
            plt.ylabel('Tasa de Anomalías', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
                plt.savefig(f"{base_path}_temporal_evolution.png", dpi=self.dpi, bbox_inches='tight')
            
            plt.show()

    def plot_anomaly_correlation_analysis(self, data, predictions, scores, save_path=None):
        """
        Analiza correlaciones entre características y anomalías
        
        Args:
            data (pd.DataFrame): DataFrame con datos
            predictions (np.array): Predicciones de anomalías
            scores (np.array): Scores de anomalía
            save_path (str, optional): Ruta para guardar la gráfica
        """
        # Crear DataFrame con características y anomalías
        analysis_data = data.copy()
        analysis_data['anomaly'] = predictions
        analysis_data['score'] = scores
        
        # Seleccionar características numéricas principales
        exclude_columns = [
            'measured_on', 'device', 'anomaly', 'score',
            'hour', 'day', 'month', 'year', 'day_of_week', 'day_of_year', 'week_of_year',
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos',
            'is_weekend', 'is_business_hour', 'is_night'
        ]
        
        numeric_columns = analysis_data.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numeric_columns if col not in exclude_columns]
        
        # Limitar a las características más importantes
        if len(feature_columns) > 10:
            # Calcular correlaciones con scores y seleccionar las más importantes
            correlations = []
            for col in feature_columns:
                corr = np.abs(np.corrcoef(analysis_data[col], scores)[0, 1])
                correlations.append((col, corr))
            
            correlations.sort(key=lambda x: x[1], reverse=True)
            feature_columns = [col for col, _ in correlations[:10]]
        
        # Calcular correlaciones
        correlation_data = analysis_data[feature_columns + ['anomaly', 'score']]
        correlation_matrix = correlation_data.corr()
        
        # Gráfica 1: Correlación con anomalías (binarias)
        plt.figure(figsize=self.figsize)
        anomaly_corr = correlation_matrix['anomaly'].drop(['anomaly', 'score']).sort_values(ascending=False)
        plt.barh(range(len(anomaly_corr)), np.abs(anomaly_corr.values))
        plt.yticks(range(len(anomaly_corr)))
        plt.yticklabels(anomaly_corr.index, fontsize=10)
        plt.title('Correlación con Anomalías (Binarias)', fontsize=14, fontweight='bold')
        plt.xlabel('|Correlación|', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_anomaly_correlation.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
        
        # Gráfica 2: Correlación con scores de anomalía
        plt.figure(figsize=self.figsize)
        score_corr = correlation_matrix['score'].drop(['anomaly', 'score']).sort_values(ascending=False)
        plt.barh(range(len(score_corr)), np.abs(score_corr.values))
        plt.yticks(range(len(score_corr)))
        plt.yticklabels(score_corr.index, fontsize=10)
        plt.title('Correlación con Scores de Anomalía', fontsize=14, fontweight='bold')
        plt.xlabel('|Correlación|', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            base_path = save_path.replace('.png', '') if save_path.endswith('.png') else save_path
            plt.savefig(f"{base_path}_score_correlation.png", dpi=self.dpi, bbox_inches='tight')
        
        plt.show()

    def plot_comprehensive_anomaly_analysis(self, anomaly_detector, data, cube_generator=None, save_dir=None):
        """
        Genera un análisis completo de anomalías con características OLAP
        
        Args:
            anomaly_detector: Instancia entrenada de AnomalyDetector
            data (pd.DataFrame): DataFrame con datos
            cube_generator: Instancia de OLAPCubeGenerator (opcional)
            save_dir (str, optional): Directorio para guardar las gráficas
        """
        # Verificar si el detector está entrenado de manera más robusta
        try:
            # Intentar diferentes formas de verificar si está entrenado
            is_fitted = False
            if hasattr(anomaly_detector, 'is_fitted'):
                is_fitted = anomaly_detector.is_fitted
            elif hasattr(anomaly_detector, 'scaler') and anomaly_detector.scaler is not None:
                is_fitted = True
            elif hasattr(anomaly_detector, 'model') and anomaly_detector.model is not None:
                is_fitted = True
            else:
                # Intentar hacer una predicción para verificar
                try:
                    test_pred = anomaly_detector.predict(data.head(1))
                    is_fitted = True
                except:
                    is_fitted = False
            
            if not is_fitted:
                print("❌ El detector de anomalías debe estar entrenado")
                return
                
        except Exception as e:
            print(f"❌ Error verificando el estado del detector: {str(e)}")
            return
        
        print("🔍 Generando análisis completo de anomalías...")
        
        try:
            # Obtener predicciones y scores
            predictions = anomaly_detector.predict(data)
            scores = anomaly_detector.predict_scores(data)
        except Exception as e:
            print(f"❌ Error obteniendo predicciones: {str(e)}")
            return
        
        # 1. Análisis básico de anomalías
        self.plot_anomaly_detection_with_olap_features(anomaly_detector, data, cube_generator, save_dir)
        
        # 2. Análisis por dispositivo
        if 'device' in data.columns:
            save_path = f"{save_dir}/comprehensive_device_analysis.png" if save_dir else None
            self.plot_device_anomaly_analysis(data, predictions, scores, save_path)
        
        # 3. Análisis temporal
        save_path = f"{save_dir}/comprehensive_temporal_analysis.png" if save_dir else None
        self.plot_anomaly_temporal_analysis(data, predictions, scores, save_path)
        
        # 4. Análisis de correlaciones
        save_path = f"{save_dir}/comprehensive_correlation_analysis.png" if save_dir else None
        self.plot_anomaly_correlation_analysis(data, predictions, scores, save_path)
        
        # 5. Características OLAP con anomalías
        save_path = f"{save_dir}/comprehensive_olap_features.png" if save_dir else None
        self.plot_olap_features_with_anomalies(data, predictions, save_path)
        
        # 6. Resumen estadístico
        self._print_anomaly_summary(anomaly_detector, data, predictions, scores)
        
        print("✅ Análisis completo de anomalías finalizado")

    def plot_anomaly_analysis_simple(self, anomaly_detector, data, save_dir=None):
        """
        Genera un análisis simplificado de anomalías compatible con detectores entrenados
        
        Args:
            anomaly_detector: Instancia entrenada de AnomalyDetector
            data (pd.DataFrame): DataFrame con datos
            save_dir (str, optional): Directorio para guardar las gráficas
        """
        print("🔍 Generando análisis simplificado de anomalías...")
        
        try:
            # Obtener predicciones y scores
            predictions = anomaly_detector.predict(data)
            scores = anomaly_detector.predict_scores(data)
            
            # Crear DataFrame temporal para análisis
            temp_df = data.copy()
            temp_df['anomaly'] = predictions
            temp_df['anomaly_score'] = scores
            
            # 1. Resumen básico
            self._print_anomaly_summary(anomaly_detector, data, predictions, scores)
            
            # 2. Gráfica de distribución de scores
            if save_dir:
                save_path = f"{save_dir}/anomaly_scores_distribution.png"
            else:
                save_path = None
            self.plot_anomaly_distribution(scores, save_path=save_path)
            
            # 3. Gráfica de línea temporal de anomalías
            if 'measured_on' in data.columns:
                if save_dir:
                    save_path = f"{save_dir}/anomaly_timeline.png"
                else:
                    save_path = None
                self.plot_anomaly_timeline(data, predictions, save_path=save_path)
            
            # 4. Análisis por dispositivo si está disponible
            if 'device' in data.columns:
                if save_dir:
                    save_path = f"{save_dir}/device_anomaly_analysis.png"
                else:
                    save_path = None
                self.plot_device_anomaly_analysis(data, predictions, scores, save_path)
            
            print("✅ Análisis simplificado de anomalías finalizado")
            
        except Exception as e:
            print(f"❌ Error en análisis de anomalías: {str(e)}")
            print("🔍 Intentando análisis básico...")
            
            try:
                # Análisis básico sin gráficas
                predictions = anomaly_detector.predict(data)
                scores = anomaly_detector.predict_scores(data)
                
                print(f"\n📊 ANÁLISIS BÁSICO:")
                print(f"   Total de muestras: {len(data):,}")
                print(f"   Anomalías detectadas: {np.sum(predictions):,}")
                print(f"   Tasa de anomalías: {np.sum(predictions)/len(data)*100:.2f}%")
                print(f"   Score promedio: {np.mean(scores):.4f}")
                
            except Exception as e2:
                print(f"❌ Error también en análisis básico: {str(e2)}")

    def _print_anomaly_summary(self, anomaly_detector, data, predictions, scores):
        """
        Imprime un resumen estadístico de las anomalías detectadas
        
        Args:
            anomaly_detector: Instancia entrenada de AnomalyDetector
            data (pd.DataFrame): DataFrame con datos
            predictions (np.array): Predicciones de anomalías
            scores (np.array): Scores de anomalía
        """
        print("\n" + "="*60)
        print("📊 RESUMEN DE ANOMALÍAS DETECTADAS")
        print("="*60)
        
        # Estadísticas básicas
        n_total = len(predictions)
        n_anomalies = np.sum(predictions)
        anomaly_rate = n_anomalies / n_total * 100
        
        print(f"📈 Total de muestras: {n_total:,}")
        print(f"🚨 Anomalías detectadas: {n_anomalies:,}")
        print(f"📊 Tasa de anomalías: {anomaly_rate:.2f}%")
        try:
            print(f"🎯 Contaminación esperada: {anomaly_detector.contamination*100:.1f}%")
        except:
            print(f"🎯 Contaminación esperada: 5.0% (valor por defecto)")
        try:
            print(f"📏 Umbral de anomalía: {anomaly_detector.anomaly_threshold_:.4f}")
        except:
            print(f"📏 Umbral de anomalía: No disponible")
        
        # Estadísticas de scores
        print(f"\n📊 Estadísticas de Scores:")
        print(f"   Media: {np.mean(scores):.4f}")
        print(f"   Desv. Est.: {np.std(scores):.4f}")
        print(f"   Mínimo: {np.min(scores):.4f}")
        print(f"   Máximo: {np.max(scores):.4f}")
        print(f"   Mediana: {np.median(scores):.4f}")
        
        # Información del modelo
        print(f"\n🤖 Información del Modelo:")
        try:
            print(f"   Método: {anomaly_detector.method}")
            if anomaly_detector.method == 'kmeans':
                if hasattr(anomaly_detector, 'n_clusters'):
                    print(f"   Clusters: {anomaly_detector.n_clusters}")
                if hasattr(anomaly_detector, 'inertia_'):
                    print(f"   Inercia: {anomaly_detector.inertia_:.2f}")
                if hasattr(anomaly_detector, 'silhouette_score_') and anomaly_detector.silhouette_score_ is not None:
                    print(f"   Silhouette Score: {anomaly_detector.silhouette_score_:.3f}")
        except Exception as e:
            print(f"   ⚠️  No se pudo obtener información completa del modelo: {str(e)}")
        
        # Análisis por dispositivo si está disponible
        if 'device' in data.columns:
            try:
                # Crear DataFrame temporal con predicciones para análisis por dispositivo
                temp_df = data.copy()
                temp_df['anomaly'] = predictions
                device_anomalies = temp_df.groupby('device')['anomaly'].agg(['count', 'sum', 'mean']).round(4)
                print(f"\n📱 Análisis por Dispositivo:")
                for device, stats in device_anomalies.iterrows():
                    print(f"   Dispositivo {device}: {stats['sum']}/{stats['count']} anomalías ({stats['mean']*100:.1f}%)")
            except Exception as e:
                print(f"⚠️  No se pudo realizar análisis por dispositivo: {str(e)}")
        
        print("="*60)