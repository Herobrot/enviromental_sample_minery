import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

class AnomalyDetector:
    """
    Clase para detectar anomalías en datos de sistemas fotovoltaicos utilizando K-Means e Isolation Forest.
    
    Esta clase está diseñada para trabajar con:
    - Datos preprocesados del DataPreprocessor
    - Características de cubos OLAP
    - Datos eléctricos, ambientales y de irradiancia
    """
    
    def __init__(self, n_clusters=5, random_state=42, contamination=0.1, method='kmeans'):
        """
        Inicializa el detector de anomalías
        
        Args:
            n_clusters (int): Número de clusters para K-Means
            random_state (int): Semilla para reproducibilidad
            contamination (float): Proporción esperada de anomalías (0.0 a 0.5)
            method (str): Método de detección ('kmeans' o 'isolation_forest')
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.contamination = contamination
        self.method = method
        
        # Modelos
        if method == 'kmeans':
            self.model = KMeans(n_clusters=n_clusters, random_state=random_state)
        elif method == 'isolation_forest':
            self.model = IsolationForest(contamination=contamination, random_state=random_state)
        else:
            raise ValueError("Método debe ser 'kmeans' o 'isolation_forest'")
        
        # Preprocesamiento
        self.scaler = StandardScaler()
        
        # Atributos del modelo
        self.is_fitted = False
        self.labels_ = None
        self.anomaly_threshold_ = None
        self.feature_names_ = None
        
        # Métricas de rendimiento
        self.inertia_ = None
        self.silhouette_score_ = None
        
    def _prepare_features(self, data):
        """
        Prepara características para el modelo de anomalías
        
        Args:
            data (pd.DataFrame): DataFrame con datos
            
        Returns:
            pd.DataFrame: DataFrame con características preparadas
        """
        df = data.copy()
        
        # Excluir columnas no numéricas y características temporales básicas
        exclude_columns = [
            'measured_on', 'device',  # Identificadores
            'hour', 'day', 'month', 'year', 'day_of_week', 'day_of_year', 'week_of_year',  # Temporales básicas
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos',  # Cíclicas
            'is_weekend', 'is_business_hour', 'is_night'  # Indicadores
        ]
        
        # Seleccionar solo columnas numéricas
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numeric_columns if col not in exclude_columns]
        
        if not feature_columns:
            raise ValueError("No se encontraron características numéricas válidas")
        
        # Filtrar datos
        features_df = df[feature_columns].copy()
        
        # Manejar valores nulos e infinitos
        features_df = features_df.replace([np.inf, -np.inf], np.nan)
        features_df = features_df.fillna(features_df.mean())
        
        # Verificar que no hay columnas con varianza cero
        zero_var_cols = features_df.columns[features_df.var() == 0]
        if len(zero_var_cols) > 0:
            print(f"⚠️  Eliminando columnas con varianza cero: {list(zero_var_cols)}")
            features_df = features_df.drop(columns=zero_var_cols)
        
        print(f"📊 Características preparadas: {len(features_df.columns)} columnas")
        print(f"📋 Columnas: {list(features_df.columns)}")
        
        return features_df
    
    def _prepare_olap_features(self, data, cube_generator=None):
        """
        Prepara características específicas de cubos OLAP para detección de anomalías
        
        Args:
            data (pd.DataFrame): DataFrame con datos originales
            cube_generator: Instancia de OLAPCubeGenerator (opcional)
            
        Returns:
            pd.DataFrame: DataFrame con características de cubos OLAP
        """
        df = data.copy()
        
        # OPTIMIZACIÓN: Muestreo para cálculos más rápidos
        sample_size = min(10000, len(df))  # Máximo 10000 muestras para cálculos
        if len(df) > sample_size:
            print(f"📊 Usando muestra de {sample_size} registros para cálculos OLAP")
            sample_df = df.sample(n=sample_size, random_state=self.random_state)
        else:
            sample_df = df
        
        # Si no se proporciona cube_generator, calcular métricas básicas
        if cube_generator is None:
            print("Calculando métricas OLAP básicas...")
            
            # Configuración básica
            panel_area = 1.6  # m² por panel
            
            # OPTIMIZACIÓN: Calcular solo las métricas más importantes
            olap_features = {}
            
            # 1. Eficiencia de Conversión (métrica más importante)
            if 'ac_power' in sample_df.columns and 'poa_irradiance' in sample_df.columns:
                olap_features['conversion_efficiency'] = (
                    sample_df['ac_power'] / 
                    (sample_df['poa_irradiance'] * panel_area + 1e-6)
                ) * 100
            
            # 2. Factor de Capacidad (segunda métrica más importante)
            if 'ac_power' in sample_df.columns:
                nominal_power = 400  # W
                olap_features['capacity_factor'] = (sample_df['ac_power'] / nominal_power) * 100
            
            # 3. Potencia DC Calculada (tercera métrica más importante)
            if 'dc_current' in sample_df.columns and 'dc_voltage' in sample_df.columns:
                olap_features['dc_power_calculated'] = sample_df['dc_current'] * sample_df['dc_voltage']
            
            # 4. Estabilidad DC (solo si no hay muchas características ya)
            if 'dc_current' in sample_df.columns and len(olap_features) < 4:
                if 'dc_current_rolling_std_1h' in sample_df.columns and 'dc_current_rolling_mean_1h' in sample_df.columns:
                    olap_features['dc_stability'] = (
                        sample_df['dc_current_rolling_std_1h'] / 
                        (sample_df['dc_current_rolling_mean_1h'] + 1e-6)
                    )
                else:
                    # OPTIMIZACIÓN: Usar ventana más pequeña para cálculos más rápidos
                    olap_features['dc_stability'] = (
                        sample_df['dc_current'].rolling(window=6, min_periods=1).std() /
                        (sample_df['dc_current'].rolling(window=6, min_periods=1).mean() + 1e-6)
                    )
            
            # 5. Impacto Ambiental sobre Corriente (solo si no hay muchas características ya)
            if 'ambient_temperature' in sample_df.columns and 'dc_current' in sample_df.columns and len(olap_features) < 5:
                olap_features['temp_current_impact'] = (
                    sample_df['ambient_temperature'] * sample_df['dc_current']
                ) / (sample_df['ambient_temperature'] + 273.15)
            
            # Crear DataFrame con características OLAP
            olap_df = pd.DataFrame(olap_features)
            
            # OPTIMIZACIÓN: Aplicar las métricas calculadas al dataset completo
            if len(df) > sample_size:
                # Interpolar/extrapolar las métricas al dataset completo
                for col in olap_df.columns:
                    if col in df.columns:
                        continue
                    
                    # Crear la métrica para todo el dataset
                    if col == 'conversion_efficiency' and 'ac_power' in df.columns and 'poa_irradiance' in df.columns:
                        df[col] = (df['ac_power'] / (df['poa_irradiance'] * panel_area + 1e-6)) * 100
                    elif col == 'capacity_factor' and 'ac_power' in df.columns:
                        df[col] = (df['ac_power'] / nominal_power) * 100
                    elif col == 'dc_power_calculated' and 'dc_current' in df.columns and 'dc_voltage' in df.columns:
                        df[col] = df['dc_current'] * df['dc_voltage']
                    elif col == 'dc_stability' and 'dc_current' in df.columns:
                        if 'dc_current_rolling_std_1h' in df.columns and 'dc_current_rolling_mean_1h' in df.columns:
                            df[col] = (df['dc_current_rolling_std_1h'] / (df['dc_current_rolling_mean_1h'] + 1e-6))
                        else:
                            df[col] = (df['dc_current'].rolling(window=6, min_periods=1).std() /
                                     (df['dc_current'].rolling(window=6, min_periods=1).mean() + 1e-6))
                    elif col == 'temp_current_impact' and 'ambient_temperature' in df.columns and 'dc_current' in df.columns:
                        df[col] = (df['ambient_temperature'] * df['dc_current']) / (df['ambient_temperature'] + 273.15)
            
            # Seleccionar características OLAP específicas del dataset completo
            available_olap_features = [f for f in olap_features.keys() if f in df.columns]
            
        else:
            # Si se proporciona cube_generator, usar características existentes
            olap_features = [
                'conversion_efficiency', 'dc_stability', 'temp_current_impact',
                'dc_power_calculated', 'capacity_factor'
            ]
            available_olap_features = [f for f in olap_features if f in df.columns]
        
        if not available_olap_features:
            print("⚠️  No se encontraron características OLAP, usando características estándar")
            return self._prepare_features(data)
        
        # Crear DataFrame con características OLAP
        olap_df = df[available_olap_features].copy()
        
        # OPTIMIZACIÓN: Limitar características agregadas
        exclude_columns = ['measured_on', 'device', 'hour', 'day', 'month', 'year', 
                          'day_of_week', 'day_of_year', 'week_of_year']
        
        # Agregar solo algunas características rolling más importantes (evitar duplicados)
        rolling_features = []
        for col in df.columns:
            if 'rolling_' in col and col not in exclude_columns:
                # Verificar que no esté ya en olap_df
                if col not in olap_df.columns:
                    # Priorizar características específicas
                    if any(metric in col for metric in ['ac_power', 'dc_current', 'efficiency']):
                        rolling_features.append(col)
        
        # Limitar a máximo 2 características rolling y evitar duplicados
        if rolling_features:
            # Eliminar duplicados basados en el nombre base (sin sufijos)
            unique_features = []
            seen_bases = set()
            
            for feature in rolling_features:
                # Extraer nombre base (antes del sufijo _rolling_)
                base_name = feature.split('_rolling_')[0] if '_rolling_' in feature else feature
                if base_name not in seen_bases:
                    unique_features.append(feature)
                    seen_bases.add(base_name)
            
            # Limitar a máximo 2 características únicas
            rolling_features = unique_features[:2]
            olap_df = pd.concat([olap_df, df[rolling_features]], axis=1)
        
        # Manejar valores nulos e infinitos
        olap_df = olap_df.replace([np.inf, -np.inf], np.nan)
        olap_df = olap_df.fillna(olap_df.mean())
        
        print(f"📊 Características OLAP preparadas: {len(olap_df.columns)} columnas")
        print(f"📋 Características: {list(olap_df.columns)}")
        
        return olap_df
    
    def _find_optimal_clusters(self, features_df, max_clusters=10):
        """
        Encuentra el número óptimo de clusters usando el método del codo y silhouette score
        
        Args:
            features_df (pd.DataFrame): DataFrame con características
            max_clusters (int): Número máximo de clusters a probar
            
        Returns:
            int: Número óptimo de clusters
        """
        if self.method != 'kmeans':
            return self.n_clusters
        
        print("🔍 Buscando número óptimo de clusters...")
        
        # OPTIMIZACIÓN 1: Muestreo para reducir el tamaño del dataset
        sample_size = min(5000, len(features_df))  # Máximo 5000 muestras
        if len(features_df) > sample_size:
            print(f"  📊 Usando muestra de {sample_size} registros de {len(features_df)} total")
            # Muestreo estratificado por hora del día si está disponible
            if 'hour' in features_df.index.names or 'hour' in features_df.columns:
                sample_df = features_df.groupby('hour').apply(
                    lambda x: x.sample(n=min(len(x), sample_size // 24), random_state=self.random_state)
                ).reset_index(drop=True)
            else:
                sample_df = features_df.sample(n=sample_size, random_state=self.random_state)
        else:
            sample_df = features_df
        
        # Escalar características
        features_scaled = self.scaler.fit_transform(sample_df)
        
        # OPTIMIZACIÓN 2: Límites más razonables para el número de clusters
        max_clusters = min(max_clusters, len(sample_df) // 20)  # Mínimo 20 muestras por cluster
        max_clusters = min(max_clusters, 8)  # Máximo 8 clusters
        
        # OPTIMIZACIÓN 3: Rango más inteligente
        if len(sample_df) < 100:
            cluster_range = range(2, min(4, max_clusters + 1))
        elif len(sample_df) < 500:
            cluster_range = range(2, min(6, max_clusters + 1))
        else:
            cluster_range = range(2, max_clusters + 1)
        
        print(f"  🔢 Probando clusters: {list(cluster_range)}")
        
        # OPTIMIZACIÓN 4: Progreso visual
        inertias = []
        silhouette_scores = []
        
        for i, k in enumerate(cluster_range):
            print(f"    ⏳ Probando {k} clusters... ({i+1}/{len(cluster_range)})")
            
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            kmeans.fit(features_scaled)
            
            inertias.append(kmeans.inertia_)
            
            if k > 1:  # Silhouette score requiere al menos 2 clusters
                labels = kmeans.labels_
                silhouette_avg = silhouette_score(features_scaled, labels)
                silhouette_scores.append(silhouette_avg)
            else:
                silhouette_scores.append(0)
        
        # OPTIMIZACIÓN 5: Método del codo mejorado
        if len(inertias) > 2:
            # Calcular la segunda derivada para encontrar el codo
            inertia_diffs = np.diff(inertias)
            second_diff = np.diff(inertia_diffs)
            elbow_idx = np.argmax(second_diff) + 2  # +2 porque empezamos en k=2
        else:
            elbow_idx = 2
        
        # Silhouette score: máximo score
        if len(silhouette_scores) > 0:
            silhouette_idx = np.argmax(silhouette_scores) + 2
        else:
            silhouette_idx = 2
        
        # OPTIMIZACIÓN 6: Lógica más robusta para seleccionar el número óptimo
        if len(cluster_range) == 1:
            optimal_k = cluster_range[0]
        else:
            # Combinar ambos métodos con pesos
            optimal_k = max(elbow_idx, silhouette_idx)
            optimal_k = min(optimal_k, max(cluster_range))
            optimal_k = max(optimal_k, min(cluster_range))
        
        print(f"  📊 Codo: {elbow_idx}, Silhouette: {silhouette_idx}")
        print(f"  ✅ Número óptimo de clusters: {optimal_k}")
        
        return optimal_k
    
    def _calculate_anomaly_scores(self, features_df):
        """
        Calcula scores de anomalía basados en distancia a centroides
        
        Args:
            features_df (pd.DataFrame): DataFrame con características
            
        Returns:
            np.array: Array con scores de anomalía
        """
        if self.method == 'kmeans':
            # Calcular distancia a centroides
            features_scaled = self.scaler.transform(features_df)
            distances = self.model.transform(features_scaled)
            
            # Score de anomalía es la distancia mínima a cualquier centroide
            anomaly_scores = np.min(distances, axis=1)
            
        elif self.method == 'isolation_forest':
            # Isolation Forest ya proporciona scores de anomalía
            features_scaled = self.scaler.transform(features_df)
            anomaly_scores = -self.model.score_samples(features_scaled)
        
        return anomaly_scores
    
    def _determine_anomaly_threshold(self, anomaly_scores):
        """
        Determina el umbral de anomalía basado en el percentil
        
        Args:
            anomaly_scores (np.array): Array con scores de anomalía
            
        Returns:
            float: Umbral de anomalía
        """
        # Usar percentil basado en contamination
        threshold = np.percentile(anomaly_scores, (1 - self.contamination) * 100)
        return threshold
    
    def fit(self, data, auto_optimize_clusters=True, max_clusters=10, use_olap_features=False, cube_generator=None):
        """
        Entrena el modelo de detección de anomalías
        
        Args:
            data (pd.DataFrame): DataFrame con datos de entrenamiento
            auto_optimize_clusters (bool): Si optimizar automáticamente el número de clusters
            max_clusters (int): Número máximo de clusters para optimización
            use_olap_features (bool): Si usar características específicas de cubos OLAP
            cube_generator: Instancia de OLAPCubeGenerator (opcional)
            
        Returns:
            self: Instancia del modelo entrenado
        """
        print(f"🚀 Entrenando detector de anomalías ({self.method})...")
        
        # Preparar características
        if use_olap_features:
            features_df = self._prepare_olap_features(data, cube_generator)
        else:
            features_df = self._prepare_features(data)
        
        self.feature_names_ = list(features_df.columns)
        
        # Escalar características
        features_scaled = self.scaler.fit_transform(features_df)
        
        # Optimizar número de clusters si es necesario
        if auto_optimize_clusters and self.method == 'kmeans':
            optimal_clusters = self._find_optimal_clusters(features_df, max_clusters)
            self.n_clusters = optimal_clusters
            self.model = KMeans(n_clusters=optimal_clusters, random_state=self.random_state)
        
        # Entrenar modelo
        if self.method == 'kmeans':
            self.model.fit(features_scaled)
            self.labels_ = self.model.labels_
            self.inertia_ = self.model.inertia_
            
            # Calcular silhouette score
            if self.n_clusters > 1:
                self.silhouette_score_ = silhouette_score(features_scaled, self.labels_)
            
        elif self.method == 'isolation_forest':
            self.model.fit(features_scaled)
            self.labels_ = self.model.predict(features_scaled)
        
        # Calcular scores de anomalía y umbral
        anomaly_scores = self._calculate_anomaly_scores(features_df)
        self.anomaly_threshold_ = self._determine_anomaly_threshold(anomaly_scores)
        
        self.is_fitted = True
        
        print(f"✅ Modelo entrenado exitosamente")
        print(f"  📊 Características: {len(self.feature_names_)}")
        if self.method == 'kmeans':
            print(f"  📊 Clusters: {self.n_clusters}")
            print(f"  📊 Inercia: {self.inertia_:.2f}")
            if self.silhouette_score_ is not None:
                print(f"  📊 Silhouette Score: {self.silhouette_score_:.3f}")
        print(f"  📊 Umbral de anomalía: {self.anomaly_threshold_:.4f}")
        
        return self
    
    def fit_fast(self, data, use_olap_features=False, cube_generator=None, n_clusters=5):
        """
        Entrena el modelo de detección de anomalías de forma rápida sin optimización automática
        
        Args:
            data (pd.DataFrame): DataFrame con datos de entrenamiento
            use_olap_features (bool): Si usar características específicas de cubos OLAP
            cube_generator: Instancia de OLAPCubeGenerator (opcional)
            n_clusters (int): Número fijo de clusters para K-Means
            
        Returns:
            self: Instancia del modelo entrenado
        """
        print(f"🚀 Entrenando detector de anomalías ({self.method}) - MODO RÁPIDO...")
        
        # Preparar características
        if use_olap_features:
            print("🔍 Preparando características OLAP...")
            features_df = self._prepare_olap_features(data, cube_generator)
            if features_df is None or len(features_df.columns) == 0:
                print("⚠️  No se pudieron preparar características OLAP, usando características estándar")
                features_df = self._prepare_features(data)
        else:
            features_df = self._prepare_features(data)
        
        # Eliminar duplicados de columnas
        features_df = features_df.loc[:, ~features_df.columns.duplicated()]
        self.feature_names_ = list(features_df.columns)
        
        # OPTIMIZACIÓN: Muestreo para entrenamiento más rápido
        sample_size = min(3000, len(features_df))  # Máximo 3000 muestras para entrenamiento
        if len(features_df) > sample_size:
            print(f"📊 Usando muestra de {sample_size} registros para entrenamiento")
            sample_features = features_df.sample(n=sample_size, random_state=self.random_state)
        else:
            sample_features = features_df
        
        # Escalar características
        features_scaled = self.scaler.fit_transform(sample_features)
        
        # Configurar número de clusters fijo
        if self.method == 'kmeans':
            self.n_clusters = min(n_clusters, len(sample_features) // 10)  # Mínimo 10 muestras por cluster
            self.model = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=5)
        
        # Entrenar modelo
        if self.method == 'kmeans':
            self.model.fit(features_scaled)
            self.labels_ = self.model.labels_
            self.inertia_ = self.model.inertia_
            
            # Calcular silhouette score solo si es necesario
            if self.n_clusters > 1:
                self.silhouette_score_ = silhouette_score(features_scaled, self.labels_)
            
        elif self.method == 'isolation_forest':
            self.model.fit(features_scaled)
            self.labels_ = self.model.predict(features_scaled)
        
        # Calcular scores de anomalía y umbral usando muestra
        anomaly_scores = self._calculate_anomaly_scores(sample_features)
        self.anomaly_threshold_ = self._determine_anomaly_threshold(anomaly_scores)
        
        self.is_fitted = True
        
        print(f"✅ Modelo entrenado exitosamente (MODO RÁPIDO)")
        print(f"  📊 Características: {len(self.feature_names_)}")
        if self.method == 'kmeans':
            print(f"  📊 Clusters: {self.n_clusters}")
            print(f"  📊 Inercia: {self.inertia_:.2f}")
            if self.silhouette_score_ is not None:
                print(f"  📊 Silhouette Score: {self.silhouette_score_:.3f}")
        print(f"  📊 Umbral de anomalía: {self.anomaly_threshold_:.4f}")
        
        return self
    
    def predict(self, data):
        """
        Predice anomalías en nuevos datos
        
        Args:
            data (pd.DataFrame): DataFrame con datos a predecir
            
        Returns:
            np.array: Array con predicciones (1: normal, -1: anomalía para Isolation Forest)
        """
        if not self.is_fitted:
            raise ValueError("El modelo debe ser entrenado antes de hacer predicciones")
        
        # Preparar características
        if hasattr(self, 'feature_names_') and self.feature_names_:
            # Usar las mismas características que en el entrenamiento, en el mismo orden
            available_features = [f for f in self.feature_names_ if f in data.columns]
            missing_features = set(self.feature_names_) - set(available_features)
            
            if missing_features:
                print(f"⚠️  Características faltantes: {missing_features}")
                # Rellenar características faltantes con 0
                for feature in missing_features:
                    data[feature] = 0
            
            # Asegurar el mismo orden que en entrenamiento
            features_df = data[self.feature_names_].copy()
        else:
            # Preparar características de la misma manera que en el entrenamiento
            features_df = self._prepare_features(data)
        
        # Manejar valores nulos
        features_df = features_df.replace([np.inf, -np.inf], np.nan)
        features_df = features_df.fillna(features_df.mean())
        
        # Escalar características
        features_scaled = self.scaler.transform(features_df)
        
        # Hacer predicciones
        if self.method == 'kmeans':
            # Para K-Means, usar umbral basado en scores
            anomaly_scores = self._calculate_anomaly_scores(features_df)
            predictions = (anomaly_scores > self.anomaly_threshold_).astype(int)
            # Convertir a formato estándar (0: normal, 1: anomalía)
            return predictions
        elif self.method == 'isolation_forest':
            # Isolation Forest retorna -1 para anomalías, 1 para normales
            predictions = self.model.predict(features_scaled)
            # Convertir a formato estándar (0: normal, 1: anomalía)
            return (predictions == -1).astype(int)
    
    def predict_scores(self, data):
        """
        Predice scores de anomalía en nuevos datos
        
        Args:
            data (pd.DataFrame): DataFrame con datos a predecir
            
        Returns:
            np.array: Array con scores de anomalía
        """
        if not self.is_fitted:
            raise ValueError("El modelo debe ser entrenado antes de hacer predicciones")
        
        # Preparar características
        if hasattr(self, 'feature_names_') and self.feature_names_:
            # Usar las mismas características que en el entrenamiento, en el mismo orden
            available_features = [f for f in self.feature_names_ if f in data.columns]
            missing_features = set(self.feature_names_) - set(available_features)
            
            if missing_features:
                # Rellenar características faltantes con 0
                for feature in missing_features:
                    data[feature] = 0
            
            # Asegurar el mismo orden que en entrenamiento
            features_df = data[self.feature_names_].copy()
        else:
            features_df = self._prepare_features(data)
        
        # Manejar valores nulos
        features_df = features_df.replace([np.inf, -np.inf], np.nan)
        features_df = features_df.fillna(features_df.mean())
        
        # Calcular scores
        return self._calculate_anomaly_scores(features_df)
    
    def get_anomaly_summary(self, data=None):
        """
        Obtiene un resumen de las anomalías detectadas
        
        Args:
            data (pd.DataFrame, optional): Datos para analizar. Si None, usa datos de entrenamiento.
            
        Returns:
            dict: Resumen de anomalías
        """
        if not self.is_fitted:
            return {"error": "El modelo debe ser entrenado primero"}
        
        if data is None:
            return {"error": "Se requieren datos para generar el resumen"}
        
        predictions = self.predict(data)
        scores = self.predict_scores(data)
        
        n_anomalies = np.sum(predictions)
        n_total = len(predictions)
        anomaly_rate = n_anomalies / n_total if n_total > 0 else 0
        
        summary = {
            'total_samples': n_total,
            'anomalies_detected': n_anomalies,
            'anomaly_rate': anomaly_rate,
            'expected_contamination': self.contamination,
            'anomaly_threshold': self.anomaly_threshold_,
            'score_statistics': {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores),
                'median': np.median(scores)
            }
        }
        
        if self.method == 'kmeans':
            summary['model_info'] = {
                'method': 'K-Means',
                'n_clusters': self.n_clusters,
                'inertia': self.inertia_,
                'silhouette_score': self.silhouette_score_
            }
        else:
            summary['model_info'] = {
                'method': 'Isolation Forest',
                'contamination': self.contamination
            }
        
        return summary
    
    def get_cluster_analysis(self):
        """
        Obtiene análisis de clusters (solo para K-Means)
        
        Returns:
            dict: Análisis de clusters
        """
        if not self.is_fitted or self.method != 'kmeans':
            return {"error": "Análisis de clusters solo disponible para K-Means"}
        
        if self.labels_ is None:
            return {"error": "No hay etiquetas de clusters disponibles"}
        
        unique_labels, counts = np.unique(self.labels_, return_counts=True)
        
        analysis = {
            'n_clusters': self.n_clusters,
            'cluster_distribution': dict(zip(unique_labels, counts)),
            'inertia': self.inertia_,
            'silhouette_score': self.silhouette_score_,
            'cluster_sizes': counts.tolist(),
            'largest_cluster': int(unique_labels[np.argmax(counts)]),
            'smallest_cluster': int(unique_labels[np.argmin(counts)])
        }
        
        return analysis
    
    def get_feature_importance(self, data=None):
        """
        Calcula la importancia de características basada en correlación con scores de anomalía
        
        Args:
            data (pd.DataFrame, optional): Datos para analizar
            
        Returns:
            pd.Series: Importancia de características
        """
        if not self.is_fitted:
            return pd.Series()
        
        if data is None:
            return pd.Series()
        
        # Preparar características
        if hasattr(self, 'feature_names_') and self.feature_names_:
            available_features = [f for f in self.feature_names_ if f in data.columns]
            features_df = data[available_features].copy()
        else:
            features_df = self._prepare_features(data)
        
        # Manejar valores nulos
        features_df = features_df.replace([np.inf, -np.inf], np.nan)
        features_df = features_df.fillna(features_df.mean())
        
        # Calcular scores de anomalía
        scores = self.predict_scores(data)
        
        # Calcular correlaciones
        correlations = []
        for col in features_df.columns:
            corr = np.abs(np.corrcoef(features_df[col], scores)[0, 1])
            correlations.append(corr)
        
        # Crear Series con importancia
        importance = pd.Series(correlations, index=features_df.columns)
        importance = importance.sort_values(ascending=False)
        
        return importance
    
    def save_model(self, filepath):
        """
        Guarda el modelo entrenado
        
        Args:
            filepath (str): Ruta del archivo para guardar
        """
        if not self.is_fitted:
            raise ValueError("El modelo debe ser entrenado antes de guardarlo")
        
        import joblib
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'n_clusters': self.n_clusters,
            'random_state': self.random_state,
            'contamination': self.contamination,
            'method': self.method,
            'anomaly_threshold_': self.anomaly_threshold_,
            'feature_names_': self.feature_names_,
            'is_fitted': self.is_fitted,
            'inertia_': self.inertia_,
            'silhouette_score_': self.silhouette_score_
        }
        
        joblib.dump(model_data, filepath)
        print(f"✅ Modelo guardado en: {filepath}")
    
    def load_model(self, filepath):
        """
        Carga un modelo entrenado
        
        Args:
            filepath (str): Ruta del archivo del modelo
        """
        import joblib
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.n_clusters = model_data['n_clusters']
        self.random_state = model_data['random_state']
        self.contamination = model_data['contamination']
        self.method = model_data['method']
        self.anomaly_threshold_ = model_data['anomaly_threshold_']
        self.feature_names_ = model_data['feature_names_']
        self.is_fitted = model_data['is_fitted']
        self.inertia_ = model_data['inertia_']
        self.silhouette_score_ = model_data['silhouette_score_']
        
        print(f"✅ Modelo cargado desde: {filepath}")
        return self
    
    def reset(self):
        """
        Reinicia el modelo a su estado inicial
        """
        if self.method == 'kmeans':
            self.model = KMeans(n_clusters=self.n_clusters, random_state=self.random_state)
        elif self.method == 'isolation_forest':
            self.model = IsolationForest(contamination=self.contamination, random_state=self.random_state)
        
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.labels_ = None
        self.anomaly_threshold_ = None
        self.feature_names_ = None
        self.inertia_ = None
        self.silhouette_score_ = None
        
        print("🔄 Modelo reiniciado")
