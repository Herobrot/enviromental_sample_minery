import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """
    Clase optimizada para preprocesar datos de 3 datasets diferentes:
    - electrical_data: Datos eléctricos (5 minutos)
    - environment_data: Datos ambientales (15 minutos)
    - irradiance_data: Datos de irradiancia (5 minutos)
    
    Optimizaciones incluidas:
    - Eliminación de columnas completamente vacías
    - Procesamiento eficiente en memoria
    - Filtrado de inversores inactivos
    """
    
    def __init__(self, chunk_size=10000, transform_electrical_to_long=False, min_non_zero_threshold=0.01):
        """
        Inicializa el preprocesador optimizado
        
        Args:
            chunk_size (int): Tamaño de chunks para procesamiento de datos masivos
            transform_electrical_to_long (bool): Si True, transforma datos eléctricos a formato largo (False por defecto para evitar explosión)
            min_non_zero_threshold (float): Umbral mínimo de valores no-cero para mantener una columna (0.01 = 1%)
        """
        self.chunk_size = chunk_size
        self.transform_electrical_to_long = transform_electrical_to_long
        self.min_non_zero_threshold = min_non_zero_threshold
        self.scaler = StandardScaler()
        self.minmax_scaler = MinMaxScaler()
        self.imputer = SimpleImputer(strategy='mean')
        
        # Configuración de frecuencias de tiempo
        self.time_frequencies = {
            'electrical': '5T',  # 5 minutos
            'environment': '15T',  # 15 minutos
            'irradiance': '5T'   # 5 minutos
        }
        
        # DataFrames de entrada (se asignan con set_data)
        self.input_data = {}
        
        # DataFrames procesados
        self.processed_data = {}
        self.features_created = False
        
        # Cache para columnas útiles y inversores activos
        self.useful_columns = {}
        self.active_inverters = []
        self.columns_removed = {}
        
        # Mapeo de nombres de columnas para limpieza
        self.column_mapping = {
            'ambient_temperature_o_149575': 'ambient_temperature',
            'wind_speed_o_149576': 'wind_speed',
            'wind_direction_o_149577': 'wind_direction',
            'poa_irradiance_o_149574': 'poa_irradiance'
        }
    
    def analyze_column_usage(self, df, dataset_name):
        """
        Analiza qué columnas tienen datos útiles y cuáles están completamente vacías o inactivas
        
        Args:
            df (pd.DataFrame): DataFrame a analizar
            dataset_name (str): Nombre del dataset
            
        Returns:
            dict: Información sobre columnas útiles e inútiles
        """
        print(f"Analizando columnas de {dataset_name}...")
        
        total_rows = len(df)
        useful_cols = ['measured_on']  # Siempre mantener la columna de tiempo
        removed_cols = []
        column_stats = {}
        
        for col in df.columns:
            if col == 'measured_on':
                continue
                
            # Contar valores no nulos y no cero
            non_null_count = df[col].notna().sum()
            non_zero_count = (df[col] != 0).sum()
            
            # Calcular porcentajes
            non_null_pct = non_null_count / total_rows
            non_zero_pct = non_zero_count / total_rows
            
            column_stats[col] = {
                'non_null_count': non_null_count,
                'non_zero_count': non_zero_count,
                'non_null_pct': non_null_pct,
                'non_zero_pct': non_zero_pct
            }
            
            # Decidir si mantener la columna
            if non_zero_pct >= self.min_non_zero_threshold:
                useful_cols.append(col)
            else:
                removed_cols.append(col)
        
        self.useful_columns[dataset_name] = useful_cols
        self.columns_removed[dataset_name] = removed_cols
        
        print(f"  ✅ Columnas útiles: {len(useful_cols)} de {len(df.columns)}")
        print(f"  🗑️  Columnas removidas: {len(removed_cols)}")
        print(f"  📊 Reducción de columnas: {len(removed_cols)/len(df.columns)*100:.1f}%")
        
        return {
            'useful_columns': useful_cols,
            'removed_columns': removed_cols,
            'column_stats': column_stats,
            'reduction_percentage': len(removed_cols)/len(df.columns)*100
        }
    
    def get_active_inverters(self, df):
        """
        Identifica inversores que realmente tienen actividad (no están completamente vacíos)
        
        Args:
            df (pd.DataFrame): DataFrame con datos eléctricos
            
        Returns:
            list: Lista de inversores activos
        """
        print("Identificando inversores activos...")
        
        active_inverters = []
        total_rows = len(df)
        
        # Obtener todos los posibles inversores
        all_inverters = self.obtener_inversores_disponibles(df)
        
        for inv_num in all_inverters:
            # Buscar columnas de este inversor
            inv_cols = [col for col in df.columns if col.startswith(f'inv_{inv_num:02d}_')]
            
            if not inv_cols:
                continue
            
            # Verificar si al menos una columna del inversor tiene datos útiles
            has_useful_data = False
            for col in inv_cols:
                non_zero_count = (df[col] != 0).sum()
                non_zero_pct = non_zero_count / total_rows
                
                if non_zero_pct >= self.min_non_zero_threshold:
                    has_useful_data = True
                    break
            
            if has_useful_data:
                active_inverters.append(inv_num)
            else:
                print(f"  🔄 Inversor {inv_num:02d} inactivo (< {self.min_non_zero_threshold*100:.1f}% datos útiles)")
        
        self.active_inverters = active_inverters
        print(f"  ✅ Inversores activos: {len(active_inverters)} de {len(all_inverters)}")
        print(f"  📊 Inversores activos: {active_inverters}")
        
        # CORRECCIÓN: Evitar división por cero
        if len(all_inverters) > 0:
            print(f"  📊 Reducción esperada de registros: {(len(all_inverters) - len(active_inverters))/len(all_inverters)*100:.1f}%")
        else:
            print("  ⚠️  No se encontraron inversores en los datos")
        
        return active_inverters
    
    def filter_useful_columns(self, df, dataset_name):
        """
        Filtra el DataFrame para mantener solo las columnas útiles
        
        Args:
            df (pd.DataFrame): DataFrame original
            dataset_name (str): Nombre del dataset
            
        Returns:
            pd.DataFrame: DataFrame filtrado
        """
        if dataset_name not in self.useful_columns:
            # Si no se ha analizado, hacer el análisis primero
            self.analyze_column_usage(df, dataset_name)
        
        useful_cols = self.useful_columns[dataset_name]
        filtered_df = df[useful_cols].copy()
        
        print(f"Dataset {dataset_name} filtrado: {len(df.columns)} → {len(filtered_df.columns)} columnas")
        return filtered_df
    
    def obtener_inversores_disponibles(self, df):
        """
        Obtiene la lista de inversores disponibles en el dataset eléctrico
        
        Args:
            df (pd.DataFrame): DataFrame con datos eléctricos
            
        Returns:
            list: Lista ordenada de números de inversores
        """
        inversores = set()
        for columna in df.columns:
            # Buscar columnas que empiecen con 'inv_' y contengan información de inversor
            if columna.startswith('inv_'):
                try:
                    # Extraer el número del inversor (segunda parte después de 'inv_')
                    partes = columna.split('_')
                    if len(partes) >= 2:
                        numero = int(partes[1])
                        inversores.add(numero)
                except (ValueError, IndexError):
                    # Si no se puede convertir a int, continuar con la siguiente columna
                    continue
        
        return sorted(inversores)
    
    def set_data(self, electrical_data=None, environment_data=None, irradiance_data=None):
        """
        Establece los DataFrames de entrada para el preprocesamiento con análisis automático
        
        Args:
            electrical_data (pd.DataFrame, optional): DataFrame con datos eléctricos
            environment_data (pd.DataFrame, optional): DataFrame con datos ambientales
            irradiance_data (pd.DataFrame, optional): DataFrame con datos de irradiancia
        """
        if electrical_data is not None:
            self.input_data['electrical'] = electrical_data.copy()
            print(f"Datos eléctricos establecidos: {len(electrical_data)} registros, {len(electrical_data.columns)} columnas")
            
            # Analizar columnas útiles y inversores activos
            self.analyze_column_usage(electrical_data, 'electrical')
            self.get_active_inverters(electrical_data)
        
        if environment_data is not None:
            self.input_data['environment'] = environment_data.copy()
            print(f"Datos ambientales establecidos: {len(environment_data)} registros, {len(environment_data.columns)} columnas")
            self.analyze_column_usage(environment_data, 'environment')
        
        if irradiance_data is not None:
            self.input_data['irradiance'] = irradiance_data.copy()
            print(f"Datos de irradiancia establecidos: {len(irradiance_data)} registros, {len(irradiance_data.columns)} columnas")
            self.analyze_column_usage(irradiance_data, 'irradiance')
    
    def _ensure_datetime_columns(self):
        """
        Asegura que todas las columnas de fecha sean de tipo datetime
        """
        for dataset_name, df in self.input_data.items():
            if df is not None and not df.empty and 'measured_on' in df.columns:
                try:
                    # Convertir a datetime
                    df['measured_on'] = pd.to_datetime(df['measured_on'], errors='coerce')
                    # Eliminar filas con fechas inválidas
                    original_count = len(df)
                    df.dropna(subset=['measured_on'], inplace=True)
                    final_count = len(df)
                    
                    if final_count < original_count:
                        print(f"Advertencia: Se eliminaron {original_count - final_count} filas con fechas inválidas en {dataset_name}")
                    
                    if final_count == 0:
                        print(f"Error: No quedaron datos válidos en {dataset_name} después de convertir fechas")
                        self.input_data[dataset_name] = pd.DataFrame()
                    else:
                        self.input_data[dataset_name] = df
                        
                except Exception as e:
                    print(f"Error convirtiendo fechas en {dataset_name}: {str(e)}")
                    self.input_data[dataset_name] = pd.DataFrame()
    
    def get_optimization_summary(self):
        """
        Obtiene un resumen de las optimizaciones aplicadas
        
        Returns:
            dict: Resumen de optimizaciones
        """
        summary = {
            'active_inverters': len(self.active_inverters),
            'total_inverters': 24,  # Basado en tu dataset
            'inverter_reduction_pct': (24 - len(self.active_inverters)) / 24 * 100,
            'columns_analysis': {}
        }
        
        for dataset_name in self.useful_columns:
            if dataset_name in self.columns_removed:
                useful_count = len(self.useful_columns[dataset_name])
                removed_count = len(self.columns_removed[dataset_name])
                total_count = useful_count + removed_count
                
                summary['columns_analysis'][dataset_name] = {
                    'useful_columns': useful_count,
                    'removed_columns': removed_count,
                    'total_columns': total_count,
                    'reduction_pct': removed_count / total_count * 100 if total_count > 0 else 0
                }
        
        return summary
    
    def filtrar_por_inversor(self, df, numero_inversor):
        """
        Filtra las columnas de un inversor específico (solo si está activo)
        
        Args:
            df (pd.DataFrame): DataFrame con datos eléctricos
            numero_inversor (int): Número del inversor
            
        Returns:
            pd.DataFrame: DataFrame con columnas del inversor específico
        """
        numero_formateado = f"{numero_inversor:02d}"
        columnas_inversor = [col for col in df.columns if col.startswith(f"inv_{numero_formateado}_")]
        
        # Filtrar solo columnas útiles del inversor
        if 'electrical' in self.useful_columns:
            columnas_inversor = [col for col in columnas_inversor if col in self.useful_columns['electrical']]
        
        columnas_finales = ['measured_on'] + columnas_inversor
        
        return df[columnas_finales]
    
    def limpiar_nombres_columnas(self, df):
        """
        Limpia los nombres de las columnas eliminando prefijos y sufijos innecesarios
        
        Args:
            df (pd.DataFrame): DataFrame a procesar
            
        Returns:
            pd.DataFrame: DataFrame con nombres de columnas limpios
        """
        columnas_limpias = {}
        
        for columna in df.columns:
            if columna == 'measured_on':
                columnas_limpias[columna] = columna
            elif columna.startswith('inv_'):
                # Para columnas de inversores, eliminar prefijo 'inv_XX_' y sufijo '_inv_XXXXXX' o '_iinv_XXXXXX'
                partes = columna.split('_')
                if len(partes) >= 3:
                    # Omitir 'inv_XX_' (primeras 2 partes)
                    nombre_intermedio = '_'.join(partes[2:])
                    
                    # CORRECCIÓN MEJORADA: Eliminar cualquier sufijo que contenga '_inv_' o '_iinv_' seguido de números
                    if '_iinv_' in nombre_intermedio:
                        nombre_final = nombre_intermedio.split('_iinv_')[0]
                    elif '_inv_' in nombre_intermedio:
                        nombre_final = nombre_intermedio.split('_inv_')[0]
                    else:
                        nombre_final = nombre_intermedio
                    
                    columnas_limpias[columna] = nombre_final
                else:
                    columnas_limpias[columna] = columna
            else:
                # Para otras columnas, usar el mapeo si existe
                if columna in self.column_mapping:
                    columnas_limpias[columna] = self.column_mapping[columna]
                else:
                    # CORRECCIÓN MEJORADA: Limpiar sufijos de identificadores en otras columnas
                    nombre_final = columna
                    if '_iinv_' in columna:
                        nombre_final = columna.split('_iinv_')[0]
                    elif '_inv_' in columna:
                        nombre_final = columna.split('_inv_')[0]
                    elif '_o_' in columna and columna.split('_o_')[-1].isdigit():
                        nombre_final = columna.split('_o_')[0]
                    
                    columnas_limpias[columna] = nombre_final
        
        # CORRECCIÓN: Manejar duplicados después de la limpieza
        df_renombrado = df.rename(columns=columnas_limpias)
        
        # Verificar si hay columnas duplicadas
        if df_renombrado.columns.duplicated().any():
            print(f"⚠️  Detectadas {df_renombrado.columns.duplicated().sum()} columnas duplicadas después de limpieza, eliminando...")
            # Mantener solo la primera ocurrencia de cada columna duplicada
            df_renombrado = df_renombrado.loc[:, ~df_renombrado.columns.duplicated()]
            print(f"📊 Columnas después de eliminar duplicados: {len(df_renombrado.columns)}")
        
        return df_renombrado
    
    def transformar_electrical_data(self, df, transform_to_long=True):
        """
        Transforma los datos eléctricos de formato ancho a largo (optimizado)
        
        Args:
            df (pd.DataFrame): DataFrame con datos eléctricos en formato ancho
            transform_to_long (bool): Si True, transforma a formato largo. Si False, mantiene formato ancho
            
        Returns:
            pd.DataFrame: DataFrame transformado
        """
        # Usar inversores activos en lugar de todos los inversores
        if not self.active_inverters:
            print("No hay inversores activos identificados, obteniendo todos los inversores disponibles...")
            self.active_inverters = self.obtener_inversores_disponibles(df)
        
        if not self.active_inverters:
            print("No se encontraron inversores activos en los datos eléctricos")
            return df
        
        print(f"Inversores activos encontrados: {len(self.active_inverters)} de 24 posibles")
        print(f"Lista de inversores activos: {self.active_inverters}")
        
        # Si no se requiere transformación a largo, limpiar nombres de columnas y agregar columna device
        if not transform_to_long:
            print("Manteniendo formato ancho (sin transformación a largo)")
            # Filtrar columnas útiles
            df_filtered = self.filter_useful_columns(df, 'electrical')
            # Limpiar nombres de columnas
            df_cleaned = self.limpiar_nombres_columnas(df_filtered)
            
            # CORRECCIÓN: Crear múltiples filas, una por cada inversor activo
            # Esto mantiene la información de todos los dispositivos en formato ancho
            if self.active_inverters:
                all_inverter_data = []
                for inversor_num in self.active_inverters:
                    # Filtrar columnas del inversor específico
                    inversor_cols = [col for col in df_filtered.columns if col.startswith(f'inv_{inversor_num:02d}_')]
                    if inversor_cols:
                        inversor_df = df_filtered[['measured_on'] + inversor_cols].copy()
                        inversor_df = self.limpiar_nombres_columnas(inversor_df)
                        inversor_df['device'] = inversor_num
                        all_inverter_data.append(inversor_df)
                
                if all_inverter_data:
                    df_cleaned = pd.concat(all_inverter_data, ignore_index=True)
                    df_cleaned = df_cleaned.sort_values(['measured_on', 'device'])
                    print(f"  ✅ Creadas {len(self.active_inverters)} filas por dispositivo: {self.active_inverters}")
                else:
                    # Fallback: usar solo el primer inversor
                    df_cleaned['device'] = self.active_inverters[0]
                    print(f"  ⚠️  Fallback: Agregada columna 'device' con valor {self.active_inverters[0]}")
            
            return df_cleaned
        
        print(f"Transformando datos de {len(self.active_inverters)} inversores activos a formato largo...")
        print(f"Registros originales: {len(df):,}")
        print(f"Registros esperados después de transformación: {len(df) * len(self.active_inverters):,}")
        
        # OPTIMIZACIÓN: Procesar por chunks para evitar explosión de memoria
        chunk_size = min(self.chunk_size, len(df) // 10)  # Chunks más pequeños para transformación
        total_chunks = (len(df) + chunk_size - 1) // chunk_size
        
        print(f"Procesando transformación en {total_chunks} chunks de {chunk_size:,} registros...")
        
        all_transformed_chunks = []
        
        for chunk_idx in range(total_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min((chunk_idx + 1) * chunk_size, len(df))
            
            print(f"  Procesando chunk {chunk_idx + 1}/{total_chunks} (registros {start_idx:,}-{end_idx:,})")
            
            # Extraer chunk del DataFrame original
            chunk_df = df.iloc[start_idx:end_idx].copy()
            
            # Lista para almacenar DataFrames de inversores para este chunk
            chunk_inversores_data = []
            
            for inversor_num in self.active_inverters:
                # Filtrar datos del inversor (solo columnas útiles)
                inversor_df = self.filtrar_por_inversor(chunk_df, inversor_num)
                
                # Verificar que el inversor tiene datos después del filtrado
                if len(inversor_df.columns) <= 1:  # Solo measured_on
                    continue
                
                # Limpiar nombres de columnas
                inversor_df = self.limpiar_nombres_columnas(inversor_df)
                
                # Agregar columna device
                inversor_df['device'] = inversor_num
                
                # Agregar a la lista del chunk
                chunk_inversores_data.append(inversor_df)
            
            # Combinar inversores del chunk actual
            if chunk_inversores_data:
                chunk_combined = pd.concat(chunk_inversores_data, ignore_index=True)
                all_transformed_chunks.append(chunk_combined)
                
                # Liberar memoria del chunk procesado
                del chunk_inversores_data
                del chunk_combined
            
            # Liberar memoria del chunk original
            del chunk_df
        
        # Combinar todos los chunks transformados
        if all_transformed_chunks:
            print("Combinando chunks transformados...")
            combined_df = pd.concat(all_transformed_chunks, ignore_index=True)
            combined_df = combined_df.sort_values(['measured_on', 'device'])
            
            # Liberar memoria de los chunks
            del all_transformed_chunks
            
            print(f"Datos transformados: {len(combined_df):,} registros, {len(combined_df.columns)} columnas")
            print(f"Multiplicación de registros: {len(combined_df) / len(df):.2f}x")
            print(f"Reducción vs todos los inversores: {len(self.active_inverters)/24*100:.1f}% de inversores procesados")
            return combined_df
        else:
            print("⚠️  No quedaron inversores con datos útiles")
            return pd.DataFrame()
    
    def clean_chunk_optimized(self, chunk):
        """
        Limpia un chunk de datos de manera optimizada
        
        Args:
            chunk (pd.DataFrame): Chunk de datos a limpiar
            
        Returns:
            pd.DataFrame: Chunk limpio
        """
        # Eliminar filas completamente vacías
        chunk = chunk.dropna(how='all')
        
        if chunk.empty:
            return chunk
        
        # Preservar la columna de fecha si existe
        date_column = None
        if 'measured_on' in chunk.columns:
            date_column = chunk['measured_on'].copy()
        
        # Manejar valores nulos solo en columnas numéricas
        numeric_columns = chunk.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 0:
            # Usar median en lugar de mean para ser más robusto ante outliers
            imputer = SimpleImputer(strategy='median')
            chunk[numeric_columns] = imputer.fit_transform(chunk[numeric_columns])
        
        # Eliminar valores infinitos
        chunk = chunk.replace([np.inf, -np.inf], np.nan)
        
        # Eliminar filas con valores nulos, pero preservar la columna de fecha
        if date_column is not None:
            # Restaurar la columna de fecha
            chunk['measured_on'] = date_column
            # Eliminar filas donde todas las columnas numéricas sean nulas
            numeric_cols = chunk.select_dtypes(include=[np.number]).columns
            numeric_cols = [col for col in numeric_cols if col != 'measured_on']
            if len(numeric_cols) > 0:
                chunk = chunk.dropna(subset=numeric_cols, how='all')
        else:
            chunk = chunk.dropna()
        
        return chunk
    
    def process_dataset_optimized(self, dataset_name):
        """
        Procesa un dataset específico de manera optimizada
        
        Args:
            dataset_name (str): Nombre del dataset ('electrical', 'environment', 'irradiance')
            
        Returns:
            pd.DataFrame: Dataset procesado
        """
        if dataset_name not in self.input_data:
            raise ValueError(f"Dataset {dataset_name} no establecido. Use set_data() primero.")
        
        df = self.input_data[dataset_name]
        
        if df.empty:
            print(f"Dataset {dataset_name} está vacío")
            return pd.DataFrame()
        
        print(f"Procesando {dataset_name} de manera optimizada...")
        print(f"  📊 Datos originales: {len(df)} registros, {len(df.columns)} columnas")
        
        # 1. Filtrar columnas útiles PRIMERO (ahorro de memoria significativo)
        df_filtered = self.filter_useful_columns(df, dataset_name)
        
        if df_filtered.empty:
            print(f"No quedaron columnas útiles para {dataset_name}")
            return pd.DataFrame()
        
        print(f"  🔧 Después de filtrar columnas: {len(df_filtered)} registros, {len(df_filtered.columns)} columnas")
        
        # 2. Limpiar datos
        clean_df = self.clean_chunk_optimized(df_filtered)
        
        if clean_df.empty:
            print(f"No quedaron datos válidos después de la limpieza para {dataset_name}")
            return pd.DataFrame()
        
        # 3. Reajustar tiempo si es necesario
        if dataset_name == 'environment':
            clean_df = self.resample_time_series(
                clean_df, 'measured_on', '5T'
            )
        
        # 4. Limpiar nombres de columnas para environment e irradiance
        if dataset_name in ['environment', 'irradiance']:
            clean_df = self.limpiar_nombres_columnas(clean_df)
        
        # 5. Eliminar duplicados
        clean_df = clean_df.sort_values('measured_on')
        clean_df = clean_df.drop_duplicates(subset=['measured_on'])
        
        # 6. Transformar datos eléctricos si es necesario (usando solo inversores activos)
        if dataset_name == 'electrical':
            clean_df = self.transformar_electrical_data(clean_df, self.transform_electrical_to_long)
        
        print(f"  ✅ Dataset {dataset_name} procesado: {len(clean_df)} registros finales, {len(clean_df.columns)} columnas")
        return clean_df
    
    def resample_time_series(self, df, date_column, target_frequency='5T'):
        """
        Reajusta la serie temporal a una frecuencia específica
        
        Args:
            df (pd.DataFrame): DataFrame a reajustar
            date_column (str): Columna de fecha
            target_frequency (str): Frecuencia objetivo
            
        Returns:
            pd.DataFrame: DataFrame reajustado
        """
        df = df.copy()
        
        # Asegurar que la columna de fecha sea de tipo datetime
        if date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
            # Eliminar filas con fechas inválidas
            df = df.dropna(subset=[date_column])
        
        if df.empty:
            print(f"Advertencia: No quedaron datos válidos después de convertir fechas en {date_column}")
            return df
        
        # Establecer la columna de fecha como índice
        df.set_index(date_column, inplace=True)
        
        # Verificar que el índice sea DatetimeIndex
        if not isinstance(df.index, pd.DatetimeIndex):
            print(f"Error: La columna {date_column} no se pudo convertir a DatetimeIndex")
            return df.reset_index()
        
        # Reajustar a la frecuencia objetivo
        df_resampled = df.resample(target_frequency).mean()
        
        # Interpolar valores faltantes
        df_resampled = df_resampled.interpolate(method='linear')
        
        return df_resampled.reset_index()
    
    def check_data_ready(self):
        """
        Verifica que los datos estén listos para el procesamiento
        
        Returns:
            bool: True si los datos están listos, False en caso contrario
        """
        if not self.input_data:
            print("❌ No hay datos establecidos. Use set_data() primero.")
            return False
        
        # Asegurar que las columnas de fecha sean de tipo datetime
        self._ensure_datetime_columns()
        
        ready_datasets = []
        for dataset_name, df in self.input_data.items():
            if df is not None and not df.empty:
                ready_datasets.append(dataset_name)
            else:
                print(f"⚠️  Dataset {dataset_name} no está establecido o está vacío")
        
        if not ready_datasets:
            print("❌ No hay datasets válidos para procesar.")
            return False
        
        print(f"✅ Datasets listos para procesar: {ready_datasets}")
        return True
    
    def get_input_data_info(self):
        """
        Obtiene información sobre los datos de entrada establecidos
        
        Returns:
            dict: Información de los datasets de entrada
        """
        info = {}
        
        for dataset_name, df in self.input_data.items():
            if df is not None and not df.empty:
                info[dataset_name] = {
                    'shape': df.shape,
                    'columns': list(df.columns),
                    'date_range': (df['measured_on'].min(), df['measured_on'].max()),
                    'frequency': self.time_frequencies[dataset_name],
                    'useful_columns': len(self.useful_columns.get(dataset_name, [])),
                    'removed_columns': len(self.columns_removed.get(dataset_name, []))
                }
            else:
                info[dataset_name] = {'status': 'No establecido'}
        
        return info
    
    def align_time_series(self):
        """
        Alinea todas las series temporales a la misma frecuencia y rango de fechas (optimizado)
        
        Returns:
            dict: Diccionario con datasets alineados
        """
        # Verificar que hay datos establecidos
        if not self.input_data:
            raise ValueError("No hay datos establecidos. Use set_data() primero.")
        
        # Procesar todos los datasets establecidos usando el método optimizado
        for dataset_name in self.input_data.keys():
            if self.input_data[dataset_name] is not None and not self.input_data[dataset_name].empty:
                print(f"Procesando {dataset_name} de manera optimizada...")
                try:
                    processed_df = self.process_dataset_optimized(dataset_name)
                    if not processed_df.empty:
                        self.processed_data[dataset_name] = processed_df
                    else:
                        print(f"Advertencia: Dataset {dataset_name} quedó vacío después del procesamiento")
                except Exception as e:
                    print(f"Error procesando {dataset_name}: {str(e)}")
                    continue
        
        # Verificar que al menos un dataset se procesó correctamente
        if not self.processed_data:
            raise ValueError("No se pudo procesar ningún dataset correctamente")
        
        # Encontrar rango de fechas común
        date_ranges = []
        for dataset_name, df in self.processed_data.items():
            if not df.empty and 'measured_on' in df.columns:
                try:
                    date_ranges.append((df['measured_on'].min(), df['measured_on'].max()))
                except Exception as e:
                    print(f"Error obteniendo rango de fechas para {dataset_name}: {str(e)}")
                    continue
        
        if not date_ranges:
            raise ValueError("No se pudieron obtener rangos de fechas válidos de los datasets")
        
        # Encontrar intersección de fechas
        start_date = max([start for start, end in date_ranges])
        end_date = min([end for start, end in date_ranges])
        
        print(f"Rango de fechas común: {start_date} a {end_date}")
        
        # Filtrar datasets al rango común
        aligned_data = {}
        for dataset_name, df in self.processed_data.items():
            if not df.empty and 'measured_on' in df.columns:
                try:
                    mask = (df['measured_on'] >= start_date) & (df['measured_on'] <= end_date)
                    aligned_data[dataset_name] = df[mask].copy()
                    print(f"  ✅ {dataset_name} alineado: {len(aligned_data[dataset_name])} registros")
                except Exception as e:
                    print(f"Error alineando {dataset_name}: {str(e)}")
                    continue
        
        self.processed_data = aligned_data
        
        # Mostrar resumen de optimizaciones
        optimization_summary = self.get_optimization_summary()
        print("\n📊 RESUMEN DE OPTIMIZACIONES:")
        print(f"  🔄 Inversores activos: {optimization_summary['active_inverters']} de {optimization_summary['total_inverters']}")
        print(f"  📉 Reducción de inversores: {optimization_summary['inverter_reduction_pct']:.1f}%")
        
        for dataset_name, col_info in optimization_summary['columns_analysis'].items():
            print(f"  📊 {dataset_name}: {col_info['useful_columns']} columnas útiles "
                  f"({col_info['reduction_pct']:.1f}% reducción)")
        
        return aligned_data
    
    def create_time_features(self, df):
        """
        Crea características temporales
        
        Args:
            df (pd.DataFrame): DataFrame con columna 'measured_on'
            
        Returns:
            pd.DataFrame: DataFrame con características temporales
        """
        df = df.copy()
        
        # Características temporales básicas
        df['hour'] = df['measured_on'].dt.hour
        df['day'] = df['measured_on'].dt.day
        df['month'] = df['measured_on'].dt.month
        df['year'] = df['measured_on'].dt.year
        df['day_of_week'] = df['measured_on'].dt.dayofweek
        df['day_of_year'] = df['measured_on'].dt.dayofyear
        df['week_of_year'] = df['measured_on'].dt.isocalendar().week
        
        # Características cíclicas
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
        df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Indicadores de tiempo
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_business_hour'] = ((df['hour'] >= 8) & (df['hour'] <= 18)).astype(int)
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
        
        return df
    
    def create_aggregated_features(self, df, window_sizes=[1, 6, 24]):
        """
        Crea características agregadas por ventanas de tiempo
        
        Args:
            df (pd.DataFrame): DataFrame con datos
            window_sizes (list): Lista de tamaños de ventana en horas
            
        Returns:
            pd.DataFrame: DataFrame con características agregadas
        """
        df = df.copy()
        
        # Identificar columnas numéricas, excluyendo características temporales ya creadas
        exclude_columns = ['measured_on', 'device', 'hour', 'day', 'month', 'year', 
                          'day_of_week', 'day_of_year', 'week_of_year', 'hour_sin', 
                          'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos',
                          'is_weekend', 'is_business_hour', 'is_night']
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        numeric_columns = [col for col in numeric_columns if col not in exclude_columns]
        
        # Limitar a columnas clave para evitar explosión de características
        key_columns = [col for col in numeric_columns if any(keyword in col.lower() 
                      for keyword in ['power', 'current', 'voltage', 'temperature', 'irradiance'])]
        
        if not key_columns:
            key_columns = numeric_columns[:3]  # Máximo 3 columnas si no hay columnas clave
        
        print(f"  📊 Creando características agregadas para {len(key_columns)} columnas clave")
        print(f"  📋 Columnas seleccionadas: {key_columns}")
        
        # Verificar que no hay columnas duplicadas
        existing_columns = set(df.columns)
        new_features = []
        
        for window in window_sizes:
            # Calcular estadísticas móviles solo para columnas clave
            for col in key_columns:
                if col not in df.columns:
                    print(f"  ⚠️  Columna {col} no encontrada, saltando...")
                    continue
                
                # Verificar que la columna tiene datos válidos
                if df[col].isna().all() or (df[col] == 0).all():
                    print(f"  ⚠️  Columna {col} sin datos útiles, saltando...")
                    continue
                
                # Media móvil
                mean_col_name = f'{col}_rolling_mean_{window}h'
                if mean_col_name not in existing_columns:
                    df[mean_col_name] = df[col].rolling(
                        window=window*12, min_periods=1  # 12 mediciones por hora (5 min)
                    ).mean()
                    new_features.append(mean_col_name)
                
                # Desviación estándar móvil
                std_col_name = f'{col}_rolling_std_{window}h'
                if std_col_name not in existing_columns:
                    df[std_col_name] = df[col].rolling(
                        window=window*12, min_periods=1
                    ).std()
                    new_features.append(std_col_name)
                
                # Solo agregar máximo y mínimo para ventanas más grandes
                if window >= 6:
                    max_col_name = f'{col}_rolling_max_{window}h'
                    min_col_name = f'{col}_rolling_min_{window}h'
                    
                    if max_col_name not in existing_columns:
                        df[max_col_name] = df[col].rolling(
                            window=window*12, min_periods=1
                        ).max()
                        new_features.append(max_col_name)
                    
                    if min_col_name not in existing_columns:
                        df[min_col_name] = df[col].rolling(
                            window=window*12, min_periods=1
                        ).min()
                        new_features.append(min_col_name)
        
        print(f"  ✅ {len(new_features)} características agregadas creadas")
        return df
    
    def create_simple_aggregated_features(self, df, window_sizes=[1, 6]):
        """
        Crea características agregadas de manera más simple y robusta
        
        Args:
            df (pd.DataFrame): DataFrame con datos
            window_sizes (list): Lista de tamaños de ventana en horas
            
        Returns:
            pd.DataFrame: DataFrame con características agregadas
        """
        df = df.copy()
        
        # Verificar y eliminar columnas duplicadas
        if df.columns.duplicated().any():
            print(f"  ⚠️  Detectadas {df.columns.duplicated().sum()} columnas duplicadas, eliminando...")
            df = df.loc[:, ~df.columns.duplicated()]
            print(f"  📊 Columnas después de eliminar duplicados: {len(df.columns)}")
        
        # Solo usar columnas numéricas básicas (excluir características temporales)
        exclude_columns = ['measured_on', 'device', 'hour', 'day', 'month', 'year', 
                          'day_of_week', 'day_of_year', 'week_of_year', 'hour_sin', 
                          'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos',
                          'is_weekend', 'is_business_hour', 'is_night']
        
        # Obtener columnas numéricas
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        available_columns = [col for col in numeric_columns if col not in exclude_columns]
        
        # Seleccionar solo las primeras 3 columnas para evitar explosión
        selected_columns = available_columns[:3]
        
        if not selected_columns:
            print("  ⚠️  No hay columnas numéricas disponibles para características agregadas")
            return df
        
        print(f"  📊 Creando características agregadas simples para {len(selected_columns)} columnas")
        print(f"  📋 Columnas seleccionadas: {selected_columns}")
        
        new_features_count = 0
        
        for col in selected_columns:
            if col not in df.columns:
                continue
                
            # Verificar que la columna tiene datos válidos usando .all() explícitamente
            if df[col].isna().all() or (df[col] == 0).all():
                print(f"  ⚠️  Columna {col} sin datos útiles, saltando...")
                continue
            
            for window in window_sizes:
                # Solo crear media móvil para evitar demasiadas características
                feature_name = f'{col}_rolling_mean_{window}h'
                
                if feature_name not in df.columns:
                    try:
                        df[feature_name] = df[col].rolling(
                            window=window*12, min_periods=1
                        ).mean()
                        new_features_count += 1
                    except Exception as e:
                        print(f"  ⚠️  Error creando {feature_name}: {str(e)}")
                        continue
        
        print(f"  ✅ {new_features_count} características agregadas simples creadas")
        return df
    
    def create_simple_cross_dataset_features(self):
        """
        Crea características cruzadas de manera simple y robusta
        
        Returns:
            pd.DataFrame: DataFrame combinado con características cruzadas
        """
        if not self.processed_data:
            raise ValueError("Primero debe ejecutar align_time_series()")
        
        print("Creando características cruzadas simples...")
        
        # Usar electrical_data como base
        base_df = self.processed_data['electrical'].copy()
        print(f"Dataset base (electrical): {len(base_df):,} registros, {len(base_df.columns)} columnas")
        
        # Verificar y eliminar columnas duplicadas
        if base_df.columns.duplicated().any():
            print(f"⚠️  Detectadas {base_df.columns.duplicated().sum()} columnas duplicadas, eliminando...")
            base_df = base_df.loc[:, ~base_df.columns.duplicated()]
            print(f"📊 Columnas después de eliminar duplicados: {len(base_df.columns)}")
        
        # CORRECCIÓN: Mantener todas las columnas importantes, no solo las "esenciales"
        # Esto incluye características temporales y agregadas que ya se crearon
        important_cols = ['measured_on']
        if 'device' in base_df.columns:
            important_cols.append('device')
        
        # Incluir todas las columnas de potencia, corriente y voltaje
        power_cols = [col for col in base_df.columns if 'ac_power' in col.lower()]
        current_cols = [col for col in base_df.columns if 'dc_current' in col.lower()]
        voltage_cols = [col for col in base_df.columns if 'dc_voltage' in col.lower()]
        
        # Incluir características temporales si existen
        time_features = [col for col in base_df.columns if col in ['hour', 'day', 'month', 'year', 'day_of_week', 'day_of_year', 'week_of_year', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos']]
        
        # Incluir características agregadas si existen
        aggregated_features = [col for col in base_df.columns if any(x in col for x in ['rolling_mean', 'rolling_std', 'rolling_max', 'rolling_min'])]
        
        important_cols.extend(power_cols + current_cols + voltage_cols + time_features + aggregated_features)
        
        # Crear DataFrame con todas las columnas importantes
        available_cols = [col for col in important_cols if col in base_df.columns]
        combined_df = base_df[available_cols].copy()
        print(f"DataFrame base con características: {len(combined_df):,} registros, {len(combined_df.columns)} columnas")
        
        # Agregar datos de environment
        if 'environment' in self.processed_data and not self.processed_data['environment'].empty:
            env_df = self.processed_data['environment'].copy()
            
            # Verificar duplicados en environment
            if env_df.columns.duplicated().any():
                env_df = env_df.loc[:, ~env_df.columns.duplicated()]
            
            print(f"Agregando datos de environment: {len(env_df):,} registros")
            
            # Incluir todas las columnas de environment que no sean duplicadas
            env_cols_to_merge = ['measured_on']
            env_cols_to_merge.extend([col for col in env_df.columns if col != 'measured_on'])
            
            try:
                combined_df = combined_df.merge(
                    env_df[env_cols_to_merge], on='measured_on', how='left', suffixes=('', '_env')
                )
                print(f"  ✅ Environment agregado: {len(env_cols_to_merge)-1} columnas")
            except Exception as e:
                print(f"  ⚠️  Error mergeando environment: {str(e)}")
        
        # Agregar datos de irradiance
        if 'irradiance' in self.processed_data and not self.processed_data['irradiance'].empty:
            irr_df = self.processed_data['irradiance'].copy()
            
            # Verificar duplicados en irradiance
            if irr_df.columns.duplicated().any():
                irr_df = irr_df.loc[:, ~irr_df.columns.duplicated()]
            
            print(f"Agregando datos de irradiance: {len(irr_df):,} registros")
            
            # Incluir todas las columnas de irradiance que no sean duplicadas
            irr_cols_to_merge = ['measured_on']
            irr_cols_to_merge.extend([col for col in irr_df.columns if col != 'measured_on'])
            
            try:
                combined_df = combined_df.merge(
                    irr_df[irr_cols_to_merge], on='measured_on', how='left', suffixes=('', '_irr')
                )
                print(f"  ✅ Irradiance agregado: {len(irr_cols_to_merge)-1} columnas")
            except Exception as e:
                print(f"  ⚠️  Error mergeando irradiance: {str(e)}")
        
        # Crear características de eficiencia
        if 'poa_irradiance' in combined_df.columns:
            print("Creando características de eficiencia...")
            # Para todas las columnas de potencia AC
            ac_power_columns = [col for col in combined_df.columns if 'ac_power' in col.lower() and not col.endswith('_efficiency')]
            
            for power_col in ac_power_columns:
                try:
                    # Eficiencia del inversor (potencia AC / irradiancia)
                    combined_df[f'{power_col}_efficiency'] = (
                        combined_df[power_col] / (combined_df['poa_irradiance'] + 1e-6)
                    )
                except Exception as e:
                    print(f"  ⚠️  Error creando eficiencia para {power_col}: {str(e)}")
        
        print("✅ Características cruzadas simples creadas.")
        print(f"   📊 DataFrame final: {len(combined_df):,} registros, {len(combined_df.columns)} columnas")
        return combined_df
    
    def create_cross_dataset_features_optimized(self):
        """
        Crea características que combinan información de múltiples datasets (optimizado)
        
        Returns:
            pd.DataFrame: DataFrame combinado con características cruzadas
        """
        if not self.processed_data:
            raise ValueError("Primero debe ejecutar align_time_series()")
        
        print("Creando características cruzadas de manera optimizada...")
        
        # Usar electrical_data como base
        base_df = self.processed_data['electrical']
        print(f"Dataset base (electrical): {len(base_df)} registros, {len(base_df.columns)} columnas")
        
        # Crear DataFrame optimizado con solo las columnas esenciales
        essential_cols = ['measured_on']
        if 'device' in base_df.columns:
            essential_cols.append('device')
        
        # Seleccionar solo columnas clave del dataset eléctrico
        power_cols = [col for col in base_df.columns if 'power' in col.lower()]
        current_cols = [col for col in base_df.columns if 'current' in col.lower()]
        voltage_cols = [col for col in base_df.columns if 'voltage' in col.lower()]
        
        essential_cols.extend(power_cols + current_cols + voltage_cols)
        
        # Crear DataFrame optimizado
        available_cols = [col for col in essential_cols if col in base_df.columns]
        combined_df = base_df[available_cols].copy()
        print(f"DataFrame base optimizado: {len(combined_df)} registros, {len(combined_df.columns)} columnas")
        
        # Agregar datos de environment (solo columnas esenciales)
        if 'environment' in self.processed_data and not self.processed_data['environment'].empty:
            env_df = self.processed_data['environment']
            print(f"Agregando datos de environment: {len(env_df)} registros")
            
            # Seleccionar solo columnas esenciales de environment
            env_essential = ['measured_on', 'ambient_temperature', 'wind_speed']
            env_cols_to_merge = [col for col in env_essential if col in env_df.columns]
            
            if len(env_cols_to_merge) > 1:  # Al menos measured_on + una variable
                combined_df = combined_df.merge(
                    env_df[env_cols_to_merge], on='measured_on', how='left', suffixes=('', '_env')
                )
                print(f"  ✅ Environment agregado: {len(env_cols_to_merge)} columnas")
        
        # Agregar datos de irradiance (solo columnas esenciales)
        if 'irradiance' in self.processed_data and not self.processed_data['irradiance'].empty:
            irr_df = self.processed_data['irradiance']
            print(f"Agregando datos de irradiance: {len(irr_df)} registros")
            
            # Seleccionar solo columnas esenciales de irradiance
            irr_essential = ['measured_on', 'poa_irradiance']
            irr_cols_to_merge = [col for col in irr_essential if col in irr_df.columns]
            
            if len(irr_cols_to_merge) > 1:  # Al menos measured_on + una variable
                combined_df = combined_df.merge(
                    irr_df[irr_cols_to_merge], on='measured_on', how='left', suffixes=('', '_irr')
                )
                print(f"  ✅ Irradiance agregado: {len(irr_cols_to_merge)} columnas")
        
        # Crear solo características de eficiencia más importantes
        if 'poa_irradiance' in combined_df.columns:
            print("Creando características de eficiencia esenciales...")
            # Solo para columnas de potencia AC (más importante que DC)
            ac_power_columns = [col for col in combined_df.columns if 'ac_power' in col]
            
            for power_col in ac_power_columns[:3]:  # Máximo 3 para evitar explosión de características
                # Eficiencia del inversor (potencia AC / irradiancia)
                combined_df[f'{power_col}_efficiency'] = (
                    combined_df[power_col] / (combined_df['poa_irradiance'] + 1e-6)
                )
        
        # Crear características de potencia calculada solo para primeros inversores
        if 'ambient_temperature' in combined_df.columns:
            print("Creando características de potencia esenciales...")
            # Solo para los primeros inversores para limitar el crecimiento
            current_columns = [col for col in combined_df.columns if 'dc_current' in col][:3]
            voltage_columns = [col for col in combined_df.columns if 'dc_voltage' in col][:3]
            
            for curr_col, volt_col in zip(current_columns, voltage_columns):
                if volt_col in combined_df.columns:
                    # Solo potencia DC calculada (más importante)
                    combined_df[f'{curr_col}_dc_power_calc'] = combined_df[curr_col] * combined_df[volt_col]
        
        print(f"✅ Características cruzadas optimizadas creadas.")
        print(f"   📊 DataFrame final: {len(combined_df)} registros, {len(combined_df.columns)} columnas")
        return combined_df
    
    def create_cross_dataset_features_chunked(self, chunk_size=None):
        """
        Crea características cruzadas procesando por chunks para evitar explosión de memoria
        
        Args:
            chunk_size (int): Tamaño de chunk. Si None, usa self.chunk_size
            
        Returns:
            pd.DataFrame: DataFrame combinado con características cruzadas
        """
        if not self.processed_data:
            raise ValueError("Primero debe ejecutar align_time_series()")
        
        if chunk_size is None:
            chunk_size = self.chunk_size
        
        print(f"Creando características cruzadas por chunks de {chunk_size:,} registros...")
        
        # Usar electrical_data como base
        base_df = self.processed_data['electrical']
        print(f"Dataset base (electrical): {len(base_df):,} registros, {len(base_df.columns)} columnas")
        
        # Verificar y eliminar columnas duplicadas en el dataset base
        if base_df.columns.duplicated().any():
            print(f"⚠️  Detectadas {base_df.columns.duplicated().sum()} columnas duplicadas en electrical, eliminando...")
            base_df = base_df.loc[:, ~base_df.columns.duplicated()]
            print(f"📊 Columnas después de eliminar duplicados: {len(base_df.columns)}")
        
        # Preparar datasets de referencia (environment e irradiance)
        env_df = None
        irr_df = None
        
        if 'environment' in self.processed_data and not self.processed_data['environment'].empty:
            env_df = self.processed_data['environment']
            # Verificar duplicados en environment
            if env_df.columns.duplicated().any():
                env_df = env_df.loc[:, ~env_df.columns.duplicated()]
            print(f"Dataset environment: {len(env_df):,} registros")
        
        if 'irradiance' in self.processed_data and not self.processed_data['irradiance'].empty:
            irr_df = self.processed_data['irradiance']
            # Verificar duplicados en irradiance
            if irr_df.columns.duplicated().any():
                irr_df = irr_df.loc[:, ~irr_df.columns.duplicated()]
            print(f"Dataset irradiance: {len(irr_df):,} registros")
        
        # Procesar por chunks
        chunk_results = []
        total_chunks = (len(base_df) + chunk_size - 1) // chunk_size
        
        for i in range(0, len(base_df), chunk_size):
            chunk_num = i // chunk_size + 1
            print(f"Procesando chunk {chunk_num}/{total_chunks} (registros {i:,}-{min(i+chunk_size, len(base_df)):,})")
            
            # Extraer chunk del dataset base
            chunk_df = base_df.iloc[i:i+chunk_size].copy()
            
            # Verificar que el chunk no tiene índices duplicados
            if chunk_df.index.duplicated().any():
                print(f"  ⚠️  Chunk {chunk_num} tiene índices duplicados, eliminando...")
                chunk_df = chunk_df[~chunk_df.index.duplicated(keep='first')]
            
            # Agregar datos de environment
            if env_df is not None:
                env_cols = ['measured_on', 'ambient_temperature', 'wind_speed']
                env_cols_available = [col for col in env_cols if col in env_df.columns]
                
                if len(env_cols_available) > 1:
                    try:
                        chunk_df = chunk_df.merge(
                            env_df[env_cols_available], on='measured_on', how='left', suffixes=('', '_env')
                        )
                    except Exception as e:
                        print(f"  ⚠️  Error mergeando environment en chunk {chunk_num}: {str(e)}")
            
            # Agregar datos de irradiance
            if irr_df is not None:
                irr_cols = ['measured_on', 'poa_irradiance']
                irr_cols_available = [col for col in irr_cols if col in irr_df.columns]
                
                if len(irr_cols_available) > 1:
                    try:
                        chunk_df = chunk_df.merge(
                            irr_df[irr_cols_available], on='measured_on', how='left', suffixes=('', '_irr')
                        )
                    except Exception as e:
                        print(f"  ⚠️  Error mergeando irradiance en chunk {chunk_num}: {str(e)}")
            
            # Crear características de eficiencia solo si hay irradiancia
            if 'poa_irradiance' in chunk_df.columns:
                ac_power_columns = [col for col in chunk_df.columns if 'ac_power' in col.lower()]
                
                for power_col in ac_power_columns[:2]:  # Máximo 2 para reducir características
                    try:
                        chunk_df[f'{power_col}_efficiency'] = (
                            chunk_df[power_col] / (chunk_df['poa_irradiance'] + 1e-6)
                        )
                    except Exception as e:
                        print(f"  ⚠️  Error creando eficiencia para {power_col}: {str(e)}")
            
            # Crear características de potencia calculada
            if 'ambient_temperature' in chunk_df.columns:
                current_columns = [col for col in chunk_df.columns if 'dc_current' in col.lower()][:2]
                voltage_columns = [col for col in chunk_df.columns if 'dc_voltage' in col.lower()][:2]
                
                for curr_col, volt_col in zip(current_columns, voltage_columns):
                    if volt_col in chunk_df.columns:
                        try:
                            chunk_df[f'{curr_col}_dc_power_calc'] = chunk_df[curr_col] * chunk_df[volt_col]
                        except Exception as e:
                            print(f"  ⚠️  Error creando potencia calculada: {str(e)}")
            
            chunk_results.append(chunk_df)
            
            # Liberar memoria del chunk procesado
            del chunk_df
        
        # Combinar todos los chunks
        print("Combinando chunks procesados...")
        try:
            combined_df = pd.concat(chunk_results, ignore_index=True)
        except Exception as e:
            print(f"❌ Error combinando chunks: {str(e)}")
            # Intentar con reset_index si hay problemas de índices
            for i, chunk in enumerate(chunk_results):
                chunk_results[i] = chunk.reset_index(drop=True)
            combined_df = pd.concat(chunk_results, ignore_index=True)
        
        # Liberar memoria de los chunks
        del chunk_results
        
        print("✅ Características cruzadas por chunks creadas.")
        print(f"   📊 DataFrame final: {len(combined_df):,} registros, {len(combined_df.columns)} columnas")
        return combined_df
    
    def normalize_features(self, df, method='standard'):
        """
        Normaliza las características numéricas
        
        Args:
            df (pd.DataFrame): DataFrame a normalizar
            method (str): Método de normalización ('standard', 'minmax')
            
        Returns:
            pd.DataFrame: DataFrame normalizado
        """
        df = df.copy()
        
        # Identificar columnas a normalizar (excluir fecha, características temporales y device)
        exclude_columns = ['measured_on', 'hour', 'day', 'month', 'year', 'day_of_week', 
                          'day_of_year', 'week_of_year', 'is_weekend', 'is_business_hour', 'is_night', 'device']
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        columns_to_normalize = [col for col in numeric_columns if col not in exclude_columns]
        
        if method == 'standard':
            df[columns_to_normalize] = self.scaler.fit_transform(df[columns_to_normalize])
        elif method == 'minmax':
            df[columns_to_normalize] = self.minmax_scaler.fit_transform(df[columns_to_normalize])
        else:
            raise ValueError("Método debe ser 'standard' o 'minmax'")
        
        return df
    
    def preprocess_all_optimized(self, normalize_method='standard'):
        """
        Ejecuta todo el pipeline de preprocesamiento optimizado
        
        Args:
            normalize_method (str): Método de normalización
            
        Returns:
            pd.DataFrame: Dataset completamente preprocesado
        """
        print("🚀 Iniciando preprocesamiento optimizado...")
        
        # Verificar que los datos estén listos
        if not self.check_data_ready():
            raise ValueError("Los datos no están listos para el procesamiento")
        
        # 1. Alinear series temporales (ya optimizado)
        print("1. Alineando series temporales de manera optimizada...")
        self.align_time_series()
        
        # 2. Crear características temporales
        print("2. Creando características temporales...")
        self.create_all_time_features()
        
        # 3. Crear características agregadas (limitadas)
        print("3. Creando características agregadas esenciales...")
        self.create_all_aggregated_features([1, 6])  # Solo ventanas de 1h y 6h
        
        # 4. Crear características cruzadas (optimizadas)
        print("4. Creando características cruzadas optimizadas...")
        combined_df = self.create_cross_dataset_features_optimized()
        
        # 5. Normalizar características
        print("5. Normalizando características...")
        final_df = self.normalize_features(combined_df, normalize_method)
        
        self.features_created = True
        print("✅ Preprocesamiento optimizado completado exitosamente!")
        
        # Mostrar estadísticas finales
        print(f"\n📊 ESTADÍSTICAS FINALES:")
        print(f"  📈 Registros finales: {len(final_df):,}")
        print(f"  📊 Columnas finales: {len(final_df.columns)}")
        print(f"  🔄 Inversores procesados: {len(self.active_inverters)} de 24")
        
        return final_df
    
    # ===== MÉTODOS MODULARES OPTIMIZADOS =====
    
    def step_1_align_time_series_optimized(self):
        """
        Paso 1: Alinear series temporales de manera optimizada
        
        Returns:
            dict: Datasets alineados
        """
        print("Paso 1: Alineando series temporales de manera optimizada...")
        
        # Verificar que los datos estén listos
        if not self.check_data_ready():
            raise ValueError("Los datos no están listos para el procesamiento")
        
        # Alinear series temporales
        aligned_data = self.align_time_series()
        
        print(f"✅ Series temporales alineadas. Datasets procesados: {list(aligned_data.keys())}")
        return aligned_data
    
    def step_2_create_time_features(self):
        """
        Paso 2: Crear características temporales para todos los datasets
        
        Returns:
            dict: Datasets con características temporales
        """
        print("Paso 2: Creando características temporales...")
        
        if not self.processed_data:
            raise ValueError("Primero debe ejecutar step_1_align_time_series_optimized()")
        
        # CORRECCIÓN: NO crear características temporales aquí
        # Las características temporales se crearán DESPUÉS de unificar los datasets en el paso 4
        print("⚠️  Características temporales se crearán después de unificar los datasets (Paso 4)")
        print("   Esto evita pérdida de características temporales durante la unificación")
        
        print("✅ Paso 2 completado (características temporales diferidas)")
        return self.processed_data
    
    def step_3_create_aggregated_features_optimized(self, window_sizes=[1, 6], use_simple=True):
        """
        Paso 3: Crear características agregadas optimizadas
        
        Args:
            window_sizes (list): Lista de tamaños de ventana en horas (reducida por defecto)
            use_simple (bool): Si True, usa el método simple para evitar errores
            
        Returns:
            dict: Datasets con características agregadas
        """
        print("Paso 3: Creando características agregadas optimizadas...")
        
        if not self.processed_data:
            raise ValueError("Primero debe ejecutar step_1_align_time_series_optimized()")
        
        for dataset_name, df in self.processed_data.items():
            if not df.empty:
                print(f"  - Creando características agregadas para {dataset_name}...")
                print(f"    📊 Dataset {dataset_name}: {len(df)} registros, {len(df.columns)} columnas")
                
                try:
                    # Verificar que el DataFrame tiene columnas numéricas
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    print(f"    📋 Columnas numéricas disponibles: {len(numeric_cols)}")
                    
                    if len(numeric_cols) == 0:
                        print(f"    ⚠️  No hay columnas numéricas en {dataset_name}, saltando...")
                        continue
                    
                    # Usar método simple por defecto para evitar errores
                    if use_simple:
                        processed_df = self.create_simple_aggregated_features(df, window_sizes)
                    else:
                        processed_df = self.create_aggregated_features(df, window_sizes)
                    
                    self.processed_data[dataset_name] = processed_df
                    
                    print(f"    ✅ {dataset_name} procesado: {len(processed_df.columns)} columnas finales")
                    
                except Exception as e:
                    print(f"    ❌ Error procesando {dataset_name}: {str(e)}")
                    print(f"    🔍 Intentando método simple...")
                    
                    try:
                        # Intentar con método simple como fallback
                        processed_df = self.create_simple_aggregated_features(df, window_sizes)
                        self.processed_data[dataset_name] = processed_df
                        print(f"    ✅ {dataset_name} procesado con método simple: {len(processed_df.columns)} columnas")
                    except Exception as e2:
                        print(f"    ❌ Error también con método simple: {str(e2)}")
                        print(f"    🔍 Información de depuración:")
                        print(f"       - Columnas: {list(df.columns)}")
                        print(f"       - Tipos de datos: {df.dtypes.value_counts()}")
                        continue
        
        print("✅ Características agregadas optimizadas creadas para todos los datasets")
        return self.processed_data
    
    def step_4_create_cross_dataset_features_optimized(self, use_chunked=True, use_simple=False):
        """
        Paso 4: Crear características cruzadas optimizadas
        
        Args:
            use_chunked (bool): Si True, usa procesamiento por chunks para evitar explosión de memoria
            use_simple (bool): Si True, usa método simple que evita problemas de índices
            
        Returns:
            pd.DataFrame: DataFrame combinado con características cruzadas
        """
        print("Paso 4: Creando características cruzadas optimizadas...")
        
        if not self.processed_data:
            raise ValueError("Primero debe ejecutar step_1_align_time_series_optimized()")
        
        # Verificar si hay muchos registros y usar método chunked si es necesario
        base_df = self.processed_data['electrical']
        
        if use_simple:
            print("Usando método simple para características cruzadas...")
            combined_df = self.create_simple_cross_dataset_features()
        elif use_chunked and len(base_df) > 100000:  # Si más de 100k registros
            print(f"Dataset grande detectado ({len(base_df):,} registros), usando procesamiento por chunks...")
            combined_df = self.create_cross_dataset_features_chunked()
        else:
            combined_df = self.create_cross_dataset_features_optimized()
        
        # CORRECCIÓN: Crear características temporales DESPUÉS de unificar los datasets
        print("Creando características temporales en el dataset unificado...")
        combined_df = self.create_time_features(combined_df)
        
        print("✅ Características cruzadas optimizadas creadas.")
        print(f"   📊 DataFrame final: {len(combined_df):,} registros, {len(combined_df.columns)} columnas")
        return combined_df
    
    def step_5_normalize_features(self, df, method='standard'):
        """
        Paso 5: Normalizar características
        
        Args:
            df (pd.DataFrame): DataFrame a normalizar
            method (str): Método de normalización ('standard', 'minmax')
            
        Returns:
            pd.DataFrame: DataFrame normalizado
        """
        print("Paso 5: Normalizando características...")
        
        if df is None or df.empty:
            raise ValueError("DataFrame vacío o None para normalizar")
        
        final_df = self.normalize_features(df, method)
        self.features_created = True
        
        print(f"✅ Características normalizadas. DataFrame final: {len(final_df)} registros, {len(final_df.columns)} columnas")
        return final_df
    
    # ===== MÉTODOS AUXILIARES OPTIMIZADOS =====
    
    def create_all_time_features(self):
        """
        Crea características temporales para todos los datasets (método interno)
        """
        for dataset_name, df in self.processed_data.items():
            if not df.empty:
                self.processed_data[dataset_name] = self.create_time_features(df)
    
    def create_all_aggregated_features(self, window_sizes=[1, 6]):
        """
        Crea características agregadas para todos los datasets (método interno optimizado)
        """
        for dataset_name, df in self.processed_data.items():
            if not df.empty:
                self.processed_data[dataset_name] = self.create_aggregated_features(df, window_sizes)
    
    def get_processing_status(self):
        """
        Obtiene el estado actual del procesamiento
        
        Returns:
            dict: Estado del procesamiento
        """
        status = {
            'data_ready': len(self.input_data) > 0,
            'time_series_aligned': len(self.processed_data) > 0,
            'time_features_created': False,
            'aggregated_features_created': False,
            'cross_features_created': False,
            'features_normalized': self.features_created,
            'datasets_processed': list(self.processed_data.keys()) if self.processed_data else [],
            'optimization_applied': len(self.active_inverters) > 0,
            'active_inverters': self.active_inverters,
            'columns_removed_summary': self.columns_removed
        }
        
        # Verificar si se crearon características temporales
        if self.processed_data:
            sample_df = next(iter(self.processed_data.values()))
            if not sample_df.empty:
                status['time_features_created'] = 'hour' in sample_df.columns
        
        # Verificar si se crearon características agregadas
        if self.processed_data:
            sample_df = next(iter(self.processed_data.values()))
            if not sample_df.empty:
                status['aggregated_features_created'] = any('rolling_' in col for col in sample_df.columns)
        
        return status
    
    def reset_processing(self):
        """
        Reinicia el estado del procesamiento
        """
        self.processed_data = {}
        self.features_created = False
        self.useful_columns = {}
        self.active_inverters = []
        self.columns_removed = {}
        print("✅ Estado de procesamiento reiniciado")
    
    def clear_memory(self):
        """
        Limpia la memoria liberando DataFrames grandes
        """
        import gc
        
        # Liberar memoria de DataFrames procesados
        for dataset_name in self.processed_data.keys():
            if dataset_name in self.processed_data:
                del self.processed_data[dataset_name]
        
        # Forzar recolección de basura
        gc.collect()
        
        print("✅ Memoria liberada")
    
    def get_memory_usage(self):
        """
        Obtiene información sobre el uso de memoria de los datasets
        
        Returns:
            dict: Información de uso de memoria
        """
        try:
            import psutil
            import os
            
            memory_info = {}
            
            # Memoria del sistema
            process = psutil.Process(os.getpid())
            memory_info['system_memory_used_mb'] = process.memory_info().rss / 1024 / 1024
            memory_info['system_memory_percent'] = process.memory_percent()
        except ImportError:
            memory_info = {'system_memory': 'psutil no disponible'}
        
        # Memoria de los datasets
        for dataset_name, df in self.processed_data.items():
            if df is not None and not df.empty:
                # Estimación de memoria del DataFrame
                memory_usage = df.memory_usage(deep=True).sum() / 1024 / 1024  # MB
                memory_info[f'{dataset_name}_memory_mb'] = memory_usage
                memory_info[f'{dataset_name}_rows'] = len(df)
                memory_info[f'{dataset_name}_columns'] = len(df.columns)
        
        return memory_info
    
    def estimate_memory_requirements(self, dataset_size, num_inverters=24, num_features=50):
        """
        Estima los requisitos de memoria para el procesamiento
        
        Args:
            dataset_size (int): Tamaño del dataset original
            num_inverters (int): Número de inversores
            num_features (int): Número estimado de características
            
        Returns:
            dict: Estimaciones de memoria
        """
        # Estimaciones aproximadas (en MB)
        base_memory_per_row = 0.001  # ~1KB por fila
        feature_memory_multiplier = 2.0  # Las características pueden duplicar el tamaño
        
        estimates = {
            'original_dataset_mb': dataset_size * base_memory_per_row,
            'transformed_wide_mb': dataset_size * base_memory_per_row * feature_memory_multiplier,
            'transformed_long_mb': dataset_size * num_inverters * base_memory_per_row * feature_memory_multiplier,
            'chunk_size_recommended': min(10000, dataset_size // 10),
            'memory_explosion_factor': num_inverters * feature_memory_multiplier
        }
        
        # Advertencias
        if estimates['transformed_long_mb'] > 1000:  # Más de 1GB
            estimates['warning'] = f"⚠️ Transformación a largo requerirá ~{estimates['transformed_long_mb']:.1f}MB. Considere usar formato ancho."
        
        if estimates['memory_explosion_factor'] > 10:
            estimates['warning'] = f"⚠️ Factor de explosión de memoria: {estimates['memory_explosion_factor']:.1f}x. Use procesamiento por chunks."
        
        return estimates
    
    def get_dataset_sizes(self):
        """
        Obtiene información sobre el tamaño de los datasets en cada paso
        
        Returns:
            dict: Información de tamaños
        """
        sizes = {}
        
        # Tamaños de datos de entrada
        for dataset_name, df in self.input_data.items():
            if df is not None and not df.empty:
                sizes[f'{dataset_name}_input'] = {
                    'rows': len(df),
                    'columns': len(df.columns),
                    'useful_columns': len(self.useful_columns.get(dataset_name, [])),
                    'removed_columns': len(self.columns_removed.get(dataset_name, []))
                }
        
        # Tamaños de datos procesados
        for dataset_name, df in self.processed_data.items():
            if df is not None and not df.empty:
                sizes[f'{dataset_name}_processed'] = {
                    'rows': len(df),
                    'columns': len(df.columns)
                }
        
        return sizes
    
    def preview_dataset(self, dataset_name, n_rows=5):
        """
        Muestra una vista previa de un dataset específico
        
        Args:
            dataset_name (str): Nombre del dataset
            n_rows (int): Número de filas a mostrar
        """
        if dataset_name in self.processed_data:
            df = self.processed_data[dataset_name]
            if not df.empty:
                print(f"Vista previa de {dataset_name} ({len(df)} filas, {len(df.columns)} columnas):")
                print(df.head(n_rows))
                print(f"\nColumnas: {list(df.columns)}")
                
                # Mostrar información de optimización si está disponible
                if dataset_name in self.columns_removed:
                    print(f"Columnas removidas: {len(self.columns_removed[dataset_name])}")
            else:
                print(f"Dataset {dataset_name} está vacío")
        else:
            print(f"Dataset {dataset_name} no encontrado en processed_data")
    
    def get_feature_summary(self):
        """
        Obtiene un resumen de las características creadas
        
        Returns:
            dict: Resumen de características
        """
        if not self.features_created:
            raise ValueError("Debe ejecutar preprocess_all_optimized() primero")
        
        if 'electrical' not in self.processed_data:
            raise ValueError("No hay datos procesados disponibles")
        
        df = self.processed_data['electrical']
        all_columns = df.columns.tolist()
        
        summary = {
            'total_features': len(all_columns),
            'time_features': [col for col in all_columns if col in ['hour', 'day', 'month', 'year', 'day_of_week', 'day_of_year', 'week_of_year']],
            'cyclic_features': [col for col in all_columns if col in ['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos']],
            'indicator_features': [col for col in all_columns if col in ['is_weekend', 'is_business_hour', 'is_night']],
            'aggregated_features': [col for col in all_columns if 'rolling_' in col],
            'cross_dataset_features': [col for col in all_columns if any(x in col for x in ['efficiency', 'thermal_efficiency', 'dc_power_calc'])],
            'optimization_summary': self.get_optimization_summary()
        }
        
        return summary
    
    def save_processed_data(self, output_path='src/data/processed_data_optimized.csv'):
        """
        Guarda los datos procesados optimizados
        
        Args:
            output_path (str): Ruta donde guardar los datos procesados
        """
        if not self.features_created:
            raise ValueError("Debe ejecutar preprocess_all_optimized() primero")
        
        if 'electrical' not in self.processed_data:
            raise ValueError("No hay datos eléctricos procesados para guardar")
        
        final_df = self.processed_data['electrical']
        final_df.to_csv(output_path, index=False)
        print(f"✅ Datos procesados optimizados guardados en: {output_path}")
        print(f"   📊 {len(final_df)} registros, {len(final_df.columns)} columnas guardadas")
    
    def get_dataset_info(self):
        """
        Obtiene información sobre los datasets establecidos
        
        Returns:
            dict: Información de los datasets
        """
        return self.get_input_data_info()
    
    def filter_useful_columns(self, df, dataset_name):
        """
        Filtra el DataFrame para mantener solo las columnas útiles
        
        Args:
            df (pd.DataFrame): DataFrame original
            dataset_name (str): Nombre del dataset
            
        Returns:
            pd.DataFrame: DataFrame filtrado
        """
        if dataset_name not in self.useful_columns:
            # Si no se ha analizado, hacer el análisis primero
            self.analyze_column_usage(df, dataset_name)
        
        useful_cols = self.useful_columns[dataset_name]
        
        # Verificar que las columnas existen en el DataFrame
        available_cols = [col for col in useful_cols if col in df.columns]
        
        if not available_cols:
            print(f"⚠️  No hay columnas útiles disponibles para {dataset_name}")
            return pd.DataFrame()
        
        filtered_df = df[available_cols].copy()
        
        print(f"  🔧 {dataset_name} filtrado: {len(df.columns)} → {len(filtered_df.columns)} columnas")
        return filtered_df