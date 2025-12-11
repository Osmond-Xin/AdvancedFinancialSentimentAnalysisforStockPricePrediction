#!/usr/bin/env python3
"""
7维情感向量几何运算类
EmotionVector Geometry Operations for 7-Dimensional Emotion Analysis

提供7维情感向量的欧几里得距离计算、PCA降维、归一化、相似度计算等几何运算功能
专为金融新闻情感分析项目设计，抽象化情感向量的常见操作

Author: Financial Data Analytics Project
Date: 2025-01-08
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Union, Optional
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from scipy.spatial.distance import cityblock, chebyshev
from scipy.stats import entropy
import warnings

class EmotionVector:
    """
    7维情感向量几何运算类
    
    支持的7种情感维度: anger, disgust, fear, joy, neutral, sadness, surprise
    提供欧几里得距离、PCA降维、相似度计算、归一化等几何运算功能
    """
    
    # 7种情感维度定义
    EMOTION_DIMENSIONS = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']
    
    def __init__(self, normalize_input: bool = True, scaler_type: str = 'standard'):
        """
        初始化情感向量几何运算器
        
        Args:
            normalize_input: 是否对输入向量进行归一化
            scaler_type: 归一化方法 ('standard', 'minmax', 'none')
        """
        self.normalize_input = normalize_input
        self.scaler_type = scaler_type
        
        # 初始化缩放器
        if scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            self.scaler = None
        
        self.is_fitted = False
        
        # PCA组件
        self.pca_model = None
        self.pca_fitted = False
        
    def _validate_emotion_vector(self, vector: Union[List, np.ndarray, pd.Series]) -> np.ndarray:
        """
        验证并转换情感向量格式
        
        Args:
            vector: 情感向量数据
            
        Returns:
            np.ndarray: 标准化的7维情感向量
        """
        # 转换为numpy数组
        if isinstance(vector, (list, tuple)):
            vector = np.array(vector)
        elif isinstance(vector, pd.Series):
            vector = vector.values
        elif not isinstance(vector, np.ndarray):
            raise TypeError(f"不支持的向量类型: {type(vector)}")
        
        # 检查维度
        if vector.ndim == 1:
            if len(vector) != 7:
                raise ValueError(f"情感向量必须是7维，实际维度: {len(vector)}")
        elif vector.ndim == 2:
            if vector.shape[1] != 7:
                raise ValueError(f"情感向量必须是7维，实际维度: {vector.shape[1]}")
        else:
            raise ValueError(f"情感向量维度错误: {vector.shape}")
        
        return vector
    
    def _ensure_2d(self, vectors: np.ndarray) -> np.ndarray:
        """确保向量是2D格式 (n_samples, 7)"""
        if vectors.ndim == 1:
            return vectors.reshape(1, -1)
        return vectors
    
    def fit(self, emotion_vectors: Union[np.ndarray, pd.DataFrame, List[List]]) -> 'EmotionVector':
        """
        拟合归一化参数
        
        Args:
            emotion_vectors: 情感向量数据集 (n_samples, 7)
            
        Returns:
            self: 返回自身用于链式调用
        """
        # 数据验证和转换
        if isinstance(emotion_vectors, pd.DataFrame):
            # 如果是DataFrame，尝试提取7维情感列
            emotion_cols = [col for col in emotion_vectors.columns 
                          if any(emotion in col.lower() for emotion in self.EMOTION_DIMENSIONS)]
            if len(emotion_cols) == 7:
                vectors = emotion_vectors[emotion_cols].values
            else:
                # 假设前7列是情感数据
                vectors = emotion_vectors.iloc[:, :7].values
        else:
            vectors = np.array(emotion_vectors)
        
        vectors = self._validate_emotion_vector(vectors)
        vectors = self._ensure_2d(vectors)
        
        # 拟合归一化器
        if self.scaler is not None and self.normalize_input:
            self.scaler.fit(vectors)
            self.is_fitted = True
        
        return self
    
    def transform(self, emotion_vectors: Union[np.ndarray, pd.DataFrame, List[List]]) -> np.ndarray:
        """
        应用归一化变换
        
        Args:
            emotion_vectors: 情感向量数据
            
        Returns:
            np.ndarray: 归一化后的情感向量
        """
        # 数据处理同fit方法
        if isinstance(emotion_vectors, pd.DataFrame):
            emotion_cols = [col for col in emotion_vectors.columns 
                          if any(emotion in col.lower() for emotion in self.EMOTION_DIMENSIONS)]
            if len(emotion_cols) == 7:
                vectors = emotion_vectors[emotion_cols].values
            else:
                vectors = emotion_vectors.iloc[:, :7].values
        else:
            vectors = np.array(emotion_vectors)
        
        vectors = self._validate_emotion_vector(vectors)
        vectors = self._ensure_2d(vectors)
        
        # 应用归一化
        if self.scaler is not None and self.normalize_input:
            if not self.is_fitted:
                warnings.warn("归一化器未拟合，将使用原始数据")
                return vectors
            return self.scaler.transform(vectors)
        
        return vectors
    
    def fit_transform(self, emotion_vectors: Union[np.ndarray, pd.DataFrame, List[List]]) -> np.ndarray:
        """
        拟合并变换数据
        
        Args:
            emotion_vectors: 情感向量数据
            
        Returns:
            np.ndarray: 归一化后的情感向量
        """
        return self.fit(emotion_vectors).transform(emotion_vectors)
    
    def euclidean_distance(self, vector1: Union[List, np.ndarray], 
                          vector2: Union[List, np.ndarray]) -> float:
        """
        计算两个情感向量之间的欧几里得距离
        
        Args:
            vector1: 第一个情感向量
            vector2: 第二个情感向量
            
        Returns:
            float: 欧几里得距离
        """
        v1 = self._validate_emotion_vector(vector1).reshape(1, -1)
        v2 = self._validate_emotion_vector(vector2).reshape(1, -1)
        
        # 应用归一化
        if self.is_fitted:
            v1 = self.transform(v1)
            v2 = self.transform(v2)
        
        return np.linalg.norm(v1 - v2)
    
    def euclidean_distance_matrix(self, vectors: Union[np.ndarray, pd.DataFrame, List[List]]) -> np.ndarray:
        """
        计算情感向量集合的欧几里得距离矩阵
        
        Args:
            vectors: 情感向量集合 (n_samples, 7)
            
        Returns:
            np.ndarray: 距离矩阵 (n_samples, n_samples)
        """
        transformed_vectors = self.fit_transform(vectors) if not self.is_fitted else self.transform(vectors)
        return euclidean_distances(transformed_vectors)
    
    def manhattan_distance(self, vector1: Union[List, np.ndarray], 
                          vector2: Union[List, np.ndarray]) -> float:
        """
        计算曼哈顿距离 (L1距离)
        
        Args:
            vector1: 第一个情感向量
            vector2: 第二个情感向量
            
        Returns:
            float: 曼哈顿距离
        """
        v1 = self._validate_emotion_vector(vector1)
        v2 = self._validate_emotion_vector(vector2)
        
        return cityblock(v1, v2)
    
    def cosine_similarity(self, vector1: Union[List, np.ndarray], 
                         vector2: Union[List, np.ndarray]) -> float:
        """
        计算余弦相似度
        
        Args:
            vector1: 第一个情感向量
            vector2: 第二个情感向量
            
        Returns:
            float: 余弦相似度 [-1, 1]
        """
        v1 = self._validate_emotion_vector(vector1).reshape(1, -1)
        v2 = self._validate_emotion_vector(vector2).reshape(1, -1)
        
        return cosine_similarity(v1, v2)[0, 0]
    
    def cosine_similarity_matrix(self, vectors: Union[np.ndarray, pd.DataFrame, List[List]]) -> np.ndarray:
        """
        计算情感向量集合的余弦相似度矩阵
        
        Args:
            vectors: 情感向量集合
            
        Returns:
            np.ndarray: 余弦相似度矩阵
        """
        transformed_vectors = self.fit_transform(vectors) if not self.is_fitted else self.transform(vectors)
        return cosine_similarity(transformed_vectors)
    
    def emotion_intensity(self, vector: Union[List, np.ndarray]) -> float:
        """
        计算情感向量的强度 (L2范数)
        
        Args:
            vector: 情感向量
            
        Returns:
            float: 情感强度
        """
        v = self._validate_emotion_vector(vector)
        return np.linalg.norm(v)
    
    def emotion_diversity(self, vector: Union[List, np.ndarray], method: str = 'entropy') -> float:
        """
        计算情感多样性
        
        Args:
            vector: 情感向量
            method: 计算方法 ('entropy', 'variance', 'gini')
            
        Returns:
            float: 情感多样性指标
        """
        v = self._validate_emotion_vector(vector)
        
        # 确保向量为正值 (对于熵计算)
        v_positive = np.abs(v) + 1e-8
        
        if method == 'entropy':
            # 标准化为概率分布
            prob = v_positive / np.sum(v_positive)
            return entropy(prob)
        elif method == 'variance':
            return np.var(v)
        elif method == 'gini':
            # 基尼系数 (不平等性度量)
            v_sorted = np.sort(v_positive)
            n = len(v_sorted)
            cumulative = np.cumsum(v_sorted)
            return (2 * np.sum((np.arange(1, n + 1) * v_sorted))) / (n * np.sum(v_sorted)) - (n + 1) / n
        else:
            raise ValueError(f"不支持的多样性计算方法: {method}")
    
    def dominant_emotion(self, vector: Union[List, np.ndarray], return_score: bool = False) -> Union[str, Tuple[str, float]]:
        """
        识别主导情感
        
        Args:
            vector: 情感向量
            return_score: 是否返回得分
            
        Returns:
            str或Tuple: 主导情感类型 (及其得分)
        """
        v = self._validate_emotion_vector(vector)
        
        dominant_idx = np.argmax(v)
        dominant_emotion = self.EMOTION_DIMENSIONS[dominant_idx]
        dominant_score = v[dominant_idx]
        
        if return_score:
            return dominant_emotion, dominant_score
        return dominant_emotion
    
    def emotion_profile(self, vector: Union[List, np.ndarray]) -> pd.Series:
        """
        生成情感档案
        
        Args:
            vector: 情感向量
            
        Returns:
            pd.Series: 情感档案
        """
        v = self._validate_emotion_vector(vector)
        
        profile = pd.Series(v, index=self.EMOTION_DIMENSIONS)
        profile.name = 'emotion_scores'
        
        return profile
    
    def fit_pca(self, vectors: Union[np.ndarray, pd.DataFrame, List[List]], 
                n_components: int = 3) -> 'EmotionVector':
        """
        拟合PCA降维模型
        
        Args:
            vectors: 情感向量数据集
            n_components: 主成分数量
            
        Returns:
            self: 返回自身
        """
        # 预处理数据
        transformed_vectors = self.fit_transform(vectors) if not self.is_fitted else self.transform(vectors)
        
        # 拟合PCA
        self.pca_model = PCA(n_components=n_components)
        self.pca_model.fit(transformed_vectors)
        self.pca_fitted = True
        
        return self
    
    def pca_transform(self, vectors: Union[np.ndarray, pd.DataFrame, List[List]]) -> np.ndarray:
        """
        应用PCA降维
        
        Args:
            vectors: 情感向量数据
            
        Returns:
            np.ndarray: 降维后的向量
        """
        if not self.pca_fitted:
            raise ValueError("PCA模型未拟合，请先调用 fit_pca()")
        
        # 预处理数据
        transformed_vectors = self.transform(vectors)
        
        return self.pca_model.transform(transformed_vectors)
    
    def pca_explained_variance_ratio(self) -> np.ndarray:
        """
        获取PCA解释方差比
        
        Returns:
            np.ndarray: 各主成分的解释方差比
        """
        if not self.pca_fitted:
            raise ValueError("PCA模型未拟合")
        
        return self.pca_model.explained_variance_ratio_
    
    def pca_components(self) -> pd.DataFrame:
        """
        获取PCA主成分
        
        Returns:
            pd.DataFrame: 主成分矩阵
        """
        if not self.pca_fitted:
            raise ValueError("PCA模型未拟合")
        
        components_df = pd.DataFrame(
            self.pca_model.components_,
            columns=self.EMOTION_DIMENSIONS,
            index=[f'PC{i+1}' for i in range(self.pca_model.n_components_)]
        )
        
        return components_df
    
    def emotion_clustering_features(self, vectors: Union[np.ndarray, pd.DataFrame, List[List]]) -> pd.DataFrame:
        """
        生成用于聚类的情感特征
        
        Args:
            vectors: 情感向量数据
            
        Returns:
            pd.DataFrame: 聚类特征
        """
        # 基础转换
        transformed_vectors = self.fit_transform(vectors) if not self.is_fitted else self.transform(vectors)
        
        n_samples = transformed_vectors.shape[0]
        features = {}
        
        # 1. 原始7维情感得分
        for i, emotion in enumerate(self.EMOTION_DIMENSIONS):
            features[f'{emotion}_score'] = transformed_vectors[:, i]
        
        # 2. 情感强度和多样性
        features['emotion_intensity'] = [self.emotion_intensity(vec) for vec in transformed_vectors]
        features['emotion_diversity'] = [self.emotion_diversity(vec) for vec in transformed_vectors]
        
        # 3. 主导情感 (数值化)
        dominant_emotions = [self.dominant_emotion(vec) for vec in transformed_vectors]
        for emotion in self.EMOTION_DIMENSIONS:
            features[f'is_dominant_{emotion}'] = [1 if dom == emotion else 0 for dom in dominant_emotions]
        
        # 4. 情感比例 (正面 vs 负面)
        positive_emotions = ['joy']
        negative_emotions = ['anger', 'disgust', 'fear', 'sadness']
        neutral_emotions = ['neutral', 'surprise']
        
        for i, vec in enumerate(transformed_vectors):
            pos_score = sum(vec[self.EMOTION_DIMENSIONS.index(e)] for e in positive_emotions)
            neg_score = sum(vec[self.EMOTION_DIMENSIONS.index(e)] for e in negative_emotions)
            neu_score = sum(vec[self.EMOTION_DIMENSIONS.index(e)] for e in neutral_emotions)
            
            total = pos_score + neg_score + neu_score + 1e-8
            
            if i == 0:
                features['positive_ratio'] = []
                features['negative_ratio'] = []
                features['neutral_ratio'] = []
            
            features['positive_ratio'].append(pos_score / total)
            features['negative_ratio'].append(neg_score / total)
            features['neutral_ratio'].append(neu_score / total)
        
        # 5. PCA特征 (如果已拟合)
        if self.pca_fitted:
            pca_features = self.pca_transform(vectors)
            for i in range(pca_features.shape[1]):
                features[f'pca_component_{i+1}'] = pca_features[:, i]
        
        return pd.DataFrame(features)
    
    def distance_to_centroid(self, vectors: Union[np.ndarray, pd.DataFrame, List[List]], 
                           centroid: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算向量到质心的距离
        
        Args:
            vectors: 情感向量数据
            centroid: 质心向量，如果为None则计算平均值作为质心
            
        Returns:
            np.ndarray: 到质心的距离
        """
        transformed_vectors = self.fit_transform(vectors) if not self.is_fitted else self.transform(vectors)
        
        if centroid is None:
            centroid = np.mean(transformed_vectors, axis=0)
        else:
            centroid = self._validate_emotion_vector(centroid)
            if self.is_fitted:
                centroid = self.transform(centroid.reshape(1, -1))[0]
        
        distances = []
        for vector in transformed_vectors:
            distance = self.euclidean_distance(vector, centroid)
            distances.append(distance)
        
        return np.array(distances)
    
    def emotion_vector_summary(self, vectors: Union[np.ndarray, pd.DataFrame, List[List]]) -> pd.DataFrame:
        """
        生成情感向量集合的统计摘要
        
        Args:
            vectors: 情感向量数据
            
        Returns:
            pd.DataFrame: 统计摘要
        """
        transformed_vectors = self.fit_transform(vectors) if not self.is_fitted else self.transform(vectors)
        
        # 基础统计
        stats_df = pd.DataFrame(transformed_vectors, columns=self.EMOTION_DIMENSIONS)
        summary = stats_df.describe()
        
        # 添加自定义统计
        additional_stats = {}
        
        # 整体统计
        additional_stats['intensity_mean'] = np.mean([self.emotion_intensity(vec) for vec in transformed_vectors])
        additional_stats['intensity_std'] = np.std([self.emotion_intensity(vec) for vec in transformed_vectors])
        additional_stats['diversity_mean'] = np.mean([self.emotion_diversity(vec) for vec in transformed_vectors])
        additional_stats['diversity_std'] = np.std([self.emotion_diversity(vec) for vec in transformed_vectors])
        
        # 主导情感分布
        dominant_emotions = [self.dominant_emotion(vec) for vec in transformed_vectors]
        emotion_counts = pd.Series(dominant_emotions).value_counts()
        for emotion in self.EMOTION_DIMENSIONS:
            additional_stats[f'dominant_{emotion}_ratio'] = emotion_counts.get(emotion, 0) / len(transformed_vectors)
        
        # 将额外统计添加为新行
        for stat_name, stat_value in additional_stats.items():
            summary.loc[stat_name] = [stat_value] * len(self.EMOTION_DIMENSIONS)
        
        return summary
    
    def __repr__(self) -> str:
        """字符串表示"""
        status = "fitted" if self.is_fitted else "not fitted"
        pca_status = f", PCA: {'fitted' if self.pca_fitted else 'not fitted'}"
        return f"EmotionVector(scaler={self.scaler_type}, {status}{pca_status})"