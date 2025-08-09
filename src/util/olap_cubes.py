#!/usr/bin/env python3
"""
Generador de Cubos OLAP para Análisis de Datos Fotovoltaicos

Esta clase crea cubos OLAP multidimensionales sin usar librerías especializadas,
utilizando pandas y numpy para el análisis de datos fotovoltaicos.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class OLAPCubeGenerator:
    """
    Generador de cubos OLAP para análisis de datos fotovoltaicos
    """
    
    def __init__(self, processed_data: pd.DataFrame):
        """
        Inicializa el generador de cubos OLAP
        
        Args:
            processed_data (pd.DataFrame): Datos preprocesados del DataPreprocessor
        """
        self.data = processed_data.copy()
        self.cubes = {}
        
        # Configuración de parámetros
        self.panel_area = 1.6  # m² por panel (ajustar según especificaciones reales)
        
        # Dimensiones disponibles
        self.temporal_dimensions = ['hour', 'day', 'month', 'year', 'day_of_week', 
                                  'is_weekend', 'is_business_hour', 'is_night']
        self.device_dimension = 'device'
        self.environmental_dimensions = ['ambient_temperature', 'wind_speed', 'wind_direction']
        
    def calculate_additional_metrics(self):
        """
        Calcula métricas adicionales necesarias para los cubos OLAP
        """
        print("Calculando métricas adicionales para cubos OLAP...")
        
        # 1. Eficiencia de Conversión
        if 'ac_power' in self.data.columns and 'poa_irradiance' in self.data.columns:
            self.data['conversion_efficiency'] = (
                self.data['ac_power'] / 
                (self.data['poa_irradiance'] * self.panel_area + 1e-6)
            ) * 100  # Convertir a porcentaje
            print("  ✅ Eficiencia de conversión calculada")
        
        # 2. Estabilidad DC
        if 'dc_current' in self.data.columns:
            # Usar características agregadas si están disponibles
            if 'dc_current_rolling_std_1h' in self.data.columns and 'dc_current_rolling_mean_1h' in self.data.columns:
                self.data['dc_stability'] = (
                    self.data['dc_current_rolling_std_1h'] / 
                    (self.data['dc_current_rolling_mean_1h'] + 1e-6)
                )
            else:
                # Calcular estabilidad usando ventana móvil
                self.data['dc_stability'] = (
                    self.data['dc_current'].rolling(window=12, min_periods=1).std() /
                    (self.data['dc_current'].rolling(window=12, min_periods=1).mean() + 1e-6)
                )
            print("  ✅ Estabilidad DC calculada")
        
        # 3. Impacto Ambiental sobre Corriente
        if 'ambient_temperature' in self.data.columns and 'dc_current' in self.data.columns:
            self.data['temp_current_impact'] = (
                self.data['ambient_temperature'] * self.data['dc_current']
            ) / (self.data['ambient_temperature'] + 273.15)
            print("  ✅ Impacto ambiental sobre corriente calculado")
        
        # 4. Potencia DC Calculada
        if 'dc_current' in self.data.columns and 'dc_voltage' in self.data.columns:
            self.data['dc_power_calculated'] = self.data['dc_current'] * self.data['dc_voltage']
            print("  ✅ Potencia DC calculada")
        
        # 5. Factor de Capacidad
        if 'ac_power' in self.data.columns:
            # Asumiendo potencia nominal de 400W por inversor
            nominal_power = 400  # W
            self.data['capacity_factor'] = (self.data['ac_power'] / nominal_power) * 100
            print("  ✅ Factor de capacidad calculado")
        
        print(f"  📊 Métricas calculadas. Columnas totales: {len(self.data.columns)}")
    
    def create_temporal_device_cube(self, 
                                  temporal_dim: str = 'hour',
                                  metrics: List[str] = None) -> Dict:
        """
        Crea cubo OLAP temporal-dispositivo
        
        Args:
            temporal_dim (str): Dimensión temporal ('hour', 'day', 'month', etc.)
            metrics (List[str]): Lista de métricas a incluir
            
        Returns:
            Dict: Cubo OLAP con estructura multidimensional
        """
        if temporal_dim not in self.temporal_dimensions:
            raise ValueError(f"Dimensión temporal '{temporal_dim}' no válida")
        
        if metrics is None:
            metrics = ['conversion_efficiency', 'dc_stability', 'temp_current_impact', 
                      'ac_power', 'dc_power_calculated', 'capacity_factor']
        
        # Filtrar métricas disponibles
        available_metrics = [m for m in metrics if m in self.data.columns]
        if not available_metrics:
            raise ValueError("Ninguna de las métricas especificadas está disponible")
        
        print(f"Creando cubo temporal-dispositivo con dimensión '{temporal_dim}'...")
        print(f"  Métricas: {available_metrics}")
        
        # Crear cubo usando groupby
        cube_data = {}
        
        for metric in available_metrics:
            # Agrupar por dimensión temporal y dispositivo
            grouped = self.data.groupby([temporal_dim, self.device_dimension])[metric].agg([
                'mean', 'std', 'min', 'max', 'count'
            ]).reset_index()
            
            # Pivotar para crear estructura de cubo
            pivot_mean = grouped.pivot(index=temporal_dim, columns=self.device_dimension, values='mean')
            pivot_std = grouped.pivot(index=temporal_dim, columns=self.device_dimension, values='std')
            pivot_min = grouped.pivot(index=temporal_dim, columns=self.device_dimension, values='min')
            pivot_max = grouped.pivot(index=temporal_dim, columns=self.device_dimension, values='max')
            
            cube_data[metric] = {
                'mean': pivot_mean,
                'std': pivot_std,
                'min': pivot_min,
                'max': pivot_max,
                'raw_data': grouped
            }
        
        # Crear estructura del cubo
        cube = {
            'dimensions': {
                'temporal': temporal_dim,
                'device': self.device_dimension
            },
            'metrics': available_metrics,
            'data': cube_data,
            'summary': {
                'temporal_values': sorted(self.data[temporal_dim].unique()),
                'device_values': sorted(self.data[self.device_dimension].unique()),
                'total_cells': len(cube_data[available_metrics[0]]['mean']) * len(cube_data[available_metrics[0]]['mean'].columns)
            }
        }
        
        print(f"  ✅ Cubo creado: {cube['summary']['total_cells']} celdas")
        return cube
    
    def create_environmental_performance_cube(self,
                                           env_dim: str = 'ambient_temperature',
                                           performance_metrics: List[str] = None) -> Dict:
        """
        Crea cubo OLAP ambiental-rendimiento
        
        Args:
            env_dim (str): Dimensión ambiental ('ambient_temperature', 'wind_speed', etc.)
            performance_metrics (List[str]): Métricas de rendimiento
            
        Returns:
            Dict: Cubo OLAP ambiental-rendimiento
        """
        if env_dim not in self.environmental_dimensions:
            raise ValueError(f"Dimensión ambiental '{env_dim}' no válida")
        
        if performance_metrics is None:
            performance_metrics = ['conversion_efficiency', 'dc_stability', 'ac_power', 'capacity_factor']
        
        # Filtrar métricas disponibles
        available_metrics = [m for m in performance_metrics if m in self.data.columns]
        if not available_metrics:
            raise ValueError("Ninguna de las métricas de rendimiento está disponible")
        
        print(f"Creando cubo ambiental-rendimiento con dimensión '{env_dim}'...")
        print(f"  Métricas de rendimiento: {available_metrics}")
        
        # Crear bins para la dimensión ambiental
        env_values = self.data[env_dim].dropna()
        if len(env_values) > 0:
            # Crear 5 bins para la dimensión ambiental
            bins = pd.cut(env_values, bins=5, labels=['Muy Bajo', 'Bajo', 'Medio', 'Alto', 'Muy Alto'])
            self.data[f'{env_dim}_binned'] = pd.cut(self.data[env_dim], bins=5, labels=['Muy Bajo', 'Bajo', 'Medio', 'Alto', 'Muy Alto'])
        else:
            print(f"  ⚠️  No hay datos válidos para {env_dim}")
            return {}
        
        cube_data = {}
        
        for metric in available_metrics:
            # Agrupar por dimensión ambiental y dispositivo
            grouped = self.data.groupby([f'{env_dim}_binned', self.device_dimension])[metric].agg([
                'mean', 'std', 'min', 'max', 'count'
            ]).reset_index()
            
            # Pivotar para crear estructura de cubo
            pivot_mean = grouped.pivot(index=f'{env_dim}_binned', columns=self.device_dimension, values='mean')
            pivot_std = grouped.pivot(index=f'{env_dim}_binned', columns=self.device_dimension, values='std')
            
            cube_data[metric] = {
                'mean': pivot_mean,
                'std': pivot_std,
                'raw_data': grouped
            }
        
        # Crear estructura del cubo
        cube = {
            'dimensions': {
                'environmental': env_dim,
                'device': self.device_dimension
            },
            'metrics': available_metrics,
            'data': cube_data,
            'summary': {
                'environmental_bins': ['Muy Bajo', 'Bajo', 'Medio', 'Alto', 'Muy Alto'],
                'device_values': sorted(self.data[self.device_dimension].unique()),
                'total_cells': len(cube_data[available_metrics[0]]['mean']) * len(cube_data[available_metrics[0]]['mean'].columns)
            }
        }
        
        print(f"  ✅ Cubo ambiental creado: {cube['summary']['total_cells']} celdas")
        return cube
    
    def generate_all_cubes(self) -> Dict:
        """
        Genera todos los cubos OLAP disponibles
        
        Returns:
            Dict: Diccionario con todos los cubos generados
        """
        print("=== GENERANDO TODOS LOS CUBOS OLAP ===")
        
        # Calcular métricas adicionales
        self.calculate_additional_metrics()
        
        # Cubo 1: Temporal-Device
        print("\n1. Generando cubo temporal-dispositivo...")
        temporal_cube = self.create_temporal_device_cube(temporal_dim='hour')
        
        # Cubo 2: Ambiental-Performance
        print("\n2. Generando cubo ambiental-rendimiento...")
        environmental_cube = self.create_environmental_performance_cube(env_dim='ambient_temperature')
        
        # Almacenar cubos
        self.cubes = {
            'temporal_device': temporal_cube,
            'environmental_performance': environmental_cube
        }
        
        print(f"\n✅ Generación completada: {len(self.cubes)} cubos creados")
        return self.cubes
    
    def get_cube_summary(self) -> Dict:
        """
        Obtiene un resumen de todos los cubos generados
        
        Returns:
            Dict: Resumen de los cubos
        """
        if not self.cubes:
            return {"error": "No hay cubos generados. Ejecute generate_all_cubes() primero."}
        
        summary = {}
        for cube_name, cube_data in self.cubes.items():
            summary[cube_name] = {
                'dimensions': cube_data['dimensions'],
                'metrics': cube_data['metrics'],
                'total_cells': cube_data['summary']['total_cells']
            }
        
        return summary
    
    def export_cube_to_csv(self, cube_name: str, output_path: str = None):
        """
        Exporta un cubo específico a archivos CSV
        
        Args:
            cube_name (str): Nombre del cubo ('temporal_device' o 'environmental_performance')
            output_path (str): Ruta de salida (opcional)
        """
        if cube_name not in self.cubes:
            print(f"❌ Cubo '{cube_name}' no encontrado")
            return
        
        cube = self.cubes[cube_name]
        
        if output_path is None:
            output_path = f"src/data/olap_cube_{cube_name}.csv"
        
        # Exportar cada métrica del cubo
        for metric in cube['metrics']:
            metric_data = cube['data'][metric]
            
            # Exportar media
            mean_file = output_path.replace('.csv', f'_{metric}_mean.csv')
            metric_data['mean'].to_csv(mean_file)
            print(f"  📊 Exportado: {mean_file}")
            
            # Exportar desviación estándar
            std_file = output_path.replace('.csv', f'_{metric}_std.csv')
            metric_data['std'].to_csv(std_file)
            print(f"  📊 Exportado: {std_file}")
        
        print(f"✅ Cubo '{cube_name}' exportado a CSV")

def example_usage():
    """
    Ejemplo de uso del generador de cubos OLAP
    """
    print("=== EJEMPLO DE USO DEL GENERADOR DE CUBOS OLAP ===")
    
    # Crear datos de ejemplo (reemplazar con datos reales del preprocesador)
    dates = pd.date_range('2017-11-01', periods=1000, freq='5T')
    
    # Simular datos procesados
    example_data = pd.DataFrame({
        'measured_on': dates,
        'device': np.random.choice([1, 2, 3, 4, 5], 1000),
        'hour': np.random.randint(0, 24, 1000),
        'day': np.random.randint(1, 32, 1000),
        'month': np.random.randint(1, 13, 1000),
        'ambient_temperature': np.random.normal(25, 10, 1000),
        'wind_speed': np.random.exponential(3, 1000),
        'dc_current': np.random.normal(5, 1, 1000),
        'dc_voltage': np.random.normal(450, 50, 1000),
        'ac_power': np.random.normal(400, 100, 1000),
        'poa_irradiance': np.random.normal(500, 200, 1000),
        'dc_current_rolling_mean_1h': np.random.normal(5, 0.5, 1000),
        'dc_current_rolling_std_1h': np.random.normal(0.5, 0.1, 1000)
    })
    
    # Inicializar generador
    generator = OLAPCubeGenerator(example_data)
    
    # Generar todos los cubos
    cubes = generator.generate_all_cubes()
    
    # Mostrar resumen
    summary = generator.get_cube_summary()
    print("\n📊 RESUMEN DE CUBOS:")
    for cube_name, cube_info in summary.items():
        print(f"\n{cube_name}:")
        print(f"  Dimensiones: {cube_info['dimensions']}")
        print(f"  Métricas: {cube_info['metrics']}")
        print(f"  Celdas totales: {cube_info['total_cells']}")
    
    # Exportar cubos
    generator.export_cube_to_csv('temporal_device')
    generator.export_cube_to_csv('environmental_performance')
    
    return generator

if __name__ == "__main__":
    example_usage() 