#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spAttClu 空间转录组聚类示例脚本
================================
本脚本演示了如何使用 spAttClu 模型对空间转录组数据进行：
1. 数据加载与预处理
2. 基于 GAT 的模型训练
3. 空间聚类（MCLUST / Leiden / Louvain）
4. 聚类结果评估（ARI, NMI, ACC）
5. 空间可视化

请根据您的数据路径、聚类数等参数修改下方配置区域。
"""

# ===================== 1. 导入依赖包 =====================
# 1. Loading package
import os
import torch
import pandas as pd
import scanpy as sc
import json
import warnings
import traceback
from sklearn import metrics
import multiprocessing as mp
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# 修改导入路径以适应新的运行环境
import sys
# 添加上级目录到路径，确保能正确识别spAttClu包
sys.path.insert(0, '/home...')
from spAttClu import spAttClu

# Run device
device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
n_clusters = 7  # 聚类数设置为7

# 2. Reading ST data - 修改为MSC数据集
dataset = "MSC_osmFISH"
base_path = '/home..../Data'
file_fold = os.path.join(base_path, dataset)


try:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", 
            message="Variable names are not unique", 
            category=UserWarning,
            module="anndata"
        )
        # 读取MSC数据
        adata = sc.read_h5ad(os.path.join(file_fold, 'SpaMask.h5ad'))
        
        # 调试信息：打印数据集基本信息
        print(f"Loaded dataset with {adata.n_obs} spots and {adata.n_vars} genes")
        
        # 检查是否有空间坐标信息
        if 'spatial' not in adata.obsm:
            print("Warning: No spatial coordinates found in obsm['spatial']")
        else:
            print(f"Spatial coordinates shape: {adata.obsm['spatial'].shape}")
            
        # 检查是否有真实标签
        if 'cluster' not in adata.obs.columns:
            print("Warning: No 'cluster' column found in obs for ground truth")
        else:
            print(f"Ground truth clusters: {adata.obs['cluster'].unique()}")
            
except Exception as e:
    print(f"Error loading data: {str(e)}")
    traceback.print_exc()
    raise

# 确保变量名唯一
adata.var_names_make_unique()

# 3. Training the model with GAT 
print("\nStarting model training...")
model = spAttClu(adata, device=device, gamma=0.1)
adata = model.train()
print("Model training completed with GAT ")

# 4. Spatial clustering and refinement
print("\nPerforming clustering...")
radius = 50
tool = 'mclust'

from spAttClu.utils import clustering
if tool == 'mclust':
   clustering(adata, n_clusters, radius=radius, method=tool, refinement=True)
elif tool in ['leiden', 'louvain']:
   clustering(adata, n_clusters, radius=radius, method=tool, start=0.1, end=2.0, increment=0.01, refinement=False)

# 5. Visualization and Evaluation
print("\nEvaluating results...")
ground_truth_col = 'cluster'

# 检查是否有mclust结果
if 'mclust' in adata.obs.columns:
    print(f"Mclust column content example: {adata.obs['mclust'].head()}")
    print("\nSelect ground truth column:")
    print("1. cluster (true labels)")
    print("2. mclust (clustering result)")
    choice = input("Enter choice (1/2): ")
    ground_truth_col = 'mclust' if choice == '2' else 'cluster'
else:
    print("Using 'cluster' as ground truth")

# 确保有真实标签
if ground_truth_col not in adata.obs.columns:
    raise ValueError(f"Column '{ground_truth_col}' not found in adata.obs")

adata.obs['ground_truth'] = adata.obs[ground_truth_col]
adata = adata[~pd.isnull(adata.obs['ground_truth'])]

# 计算评估指标
ARI = metrics.adjusted_rand_score(adata.obs['domain'], adata.obs['ground_truth'])
NMI = metrics.normalized_mutual_info_score(adata.obs['domain'], adata.obs['ground_truth'])

# 计算ACC (需要标签对齐)
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import linear_sum_assignment

def calculate_acc(y_true, y_pred):
    """
    计算聚类准确率，需要先进行标签对齐
    """
    # 编码标签为数值
    le_true = LabelEncoder()
    le_pred = LabelEncoder()
    y_true_encoded = le_true.fit_transform(y_true)
    y_pred_encoded = le_pred.fit_transform(y_pred)
    
    # 创建混淆矩阵
    max_label = max(y_true_encoded.max(), y_pred_encoded.max()) + 1
    confusion_matrix = np.zeros((max_label, max_label), dtype=np.int64)
    for i in range(len(y_true_encoded)):
        confusion_matrix[y_true_encoded[i], y_pred_encoded[i]] += 1
    
    # 使用匈牙利算法找到最佳匹配
    row_ind, col_ind = linear_sum_assignment(confusion_matrix.max() - confusion_matrix)
    
    # 计算准确率
    acc = confusion_matrix[row_ind, col_ind].sum() / len(y_true)
    return acc

ACC = calculate_acc(adata.obs['ground_truth'], adata.obs['domain'])

print(f'Dataset: {dataset}, ARI: {ARI:.4f}, NMI: {NMI:.4f}, ACC: {ACC:.4f}')

# 6. 空间可视化
print("\nGenerating spatial visualization...")

# 创建保存目录
output_dir = "/home.../output"
os.makedirs(output_dir, exist_ok=True)

# 自定义空间可视化函数 - 修改为使用标准散点图而不是sc.pl.spatial（已添加Y轴翻转实现上下颠倒）
def plot_spatial_msc(adata, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 6))
    
    # 获取空间坐标
    if 'spatial' in adata.obsm:
        coords = adata.obsm['spatial']
    elif 'X_spatial' in adata.obsm:
        coords = adata.obsm['X_spatial']
    else:
        # 如果没有明确的空间坐标，尝试使用前两个主成分
        coords = adata.obsm['X_pca'][:, :2] if 'X_pca' in adata.obsm else np.random.rand(adata.n_obs, 2)
        print("Warning: Using alternative coordinates for visualization")
    
    # 获取标签
    ground_truth_labels = adata.obs['ground_truth'].astype('category')
    domain_labels = adata.obs['domain'].astype('category')
    
    # 创建颜色映射
    n_gt_categories = len(ground_truth_labels.cat.categories)
    n_domain_categories = len(domain_labels.cat.categories)
    
    # 为每个类别分配颜色
    gt_colors = plt.cm.tab10(np.linspace(0, 1, n_gt_categories))
    domain_colors = plt.cm.tab10(np.linspace(0, 1, n_domain_categories))
    
    # 绘制真实标签（修改：Y轴坐标取反实现上下颠倒）
    for i, category in enumerate(ground_truth_labels.cat.categories):
        mask = ground_truth_labels == category
        axes[0].scatter(coords[mask, 0], -coords[mask, 1],  # Y轴坐标改为 -coords[mask, 1]
                       c=[gt_colors[i]], label=category, s=10, alpha=0.8)
    
    axes[0].set_title(f"Ground truth ({ground_truth_col})")
    axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0].axis('off')
    
    # 绘制聚类结果（修改：Y轴坐标取反实现上下颠倒）
    for i, category in enumerate(domain_labels.cat.categories):
        mask = domain_labels == category
        axes[1].scatter(coords[mask, 0], -coords[mask, 1],  # Y轴坐标改为 -coords[mask, 1]
                       c=[domain_colors[i]], label=category, s=10, alpha=0.8)
    
    axes[1].set_title(f"Domain | ARI={ARI:.4f} | NMI={NMI:.4f} | ACC={ACC:.4f}")
    axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1].axis('off')
    
    # 调整布局并保存
    plt.tight_layout()
    plt.savefig(save_path, dpi=400, bbox_inches='tight')
    plt.show()
    plt.close()

# 生成并保存图片
save_path = os.path.join(output_dir, "C_mine_MSC.jpg")
plot_spatial_msc(adata, save_path)
print(f"Spatial visualization saved to: {save_path}")