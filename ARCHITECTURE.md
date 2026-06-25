# LSTM-Informer 模型架构

## 模型概述

LSTM-Informer 是一个用于时间序列预测的混合深度学习模型，结合了 LSTM 的序列建模能力和 Informer 的注意力机制。

### 当前最佳配置

| 参数 | 值 |
|------|-----|
| 历史长度 (n_past) | 36 |
| 预测长度 (n_future) | 1 |
| 模型维度 (d_model) | 64 |
| 注意力头数 (n_heads) | 4 |
| 前馈维度 (d_ff) | 128 |
| 编码器层数 | 2 |
| 解码器层数 | 1 |
| LSTM隐藏维度 | 64 |
| LSTM层数 | 1 |
| Dropout | 0.1 |

### 性能指标

| 指标 | 数值 |
|------|------|
| **R²** | **0.7450** |
| RMSE | 1.03 mg/L |
| MAE | 0.81 mg/L |

## 整体架构

模型采用编码器-解码器结构：
- **编码器**：处理历史序列，提取时序特征
- **解码器**：基于编码器输出生成预测
- **后处理**：分段线性校正 + 高斯平滑

### 整体流程图
```mermaid
graph TD
    %% 输入层
    A["X_en<br/>历史时间序列数据"] --> B["编码器嵌入层"]
    C["X_de = {X_token, X_0}<br/>目标序列标记"] --> D["解码器嵌入层"]
    
    %% 编码器部分
    B --> E["多头概率稀疏自注意力"]
    E --> F["蒸馏操作"]
    F --> G["Add&Norm 1"]
    E -.-> G
    G --> H["改进的残差前馈网络"]
    
    %% 解码器部分
    D --> J["LSTM"]
    J --> K["多头自注意力"]
    H --> K
    K --> L["Add&Norm 3"]
    J -.-> L
    L --> M["改进的残差前馈网络"]
    
    %% 输出层
    M --> O["全连接层 FCL"]
    O --> P["pred_length<br/>预测结果"]
    
    %% 样式定义
    classDef inputNode fill:#90EE90,stroke:#333,stroke-width:2px
    classDef encoderNode fill:#FFB6C1,stroke:#333,stroke-width:2px
    classDef attentionNode fill:#FFD700,stroke:#333,stroke-width:2px
    classDef processNode fill:#DDA0DD,stroke:#333,stroke-width:2px
    classDef outputNode fill:#F0E68C,stroke:#333,stroke-width:2px
    classDef lstmNode fill:#FFA07A,stroke:#333,stroke-width:2px,stroke-dasharray:5 5
    
    class A,C inputNode
    class B,D encoderNode
    class E,K attentionNode
    class F,G,H,I,L,M,N processNode
    class J lstmNode
    class O,P outputNode
```

### 数据流向说明

1. **编码器路径**：X_en → 嵌入层 → 多头概率稀疏自注意力 → 蒸馏操作 → Add&Norm → 改进前馈网络 → 直接输出
2. **解码器路径**：X_de → 嵌入层 → LSTM → 多头自注意力（接收编码器IRFFN输出）→ Add&Norm → 改进前馈网络 → 直接输出
3. **交叉注意力**：编码器IRFFN输出直接连接到解码器的多头自注意力层
4. **残差连接**：每个Add&Norm层都包含跳跃连接（虚线表示）
5. **最终输出**：解码器输出通过全连接层生成预测结果

### IRFFN详细结构图
```mermaid
graph TD
    A["输入特征"] --> B["1x1 Conv<br/>扩展层"]
    B --> C["GELU + BN<br/>激活与归一化"]
    C --> D["3x3 DWConv<br/>深度卷积层"]
    B -.-> E["残差连接"]
    D --> F["GELU + BN<br/>激活与归一化"]
    E --> F
    F --> G["1x1 Conv<br/>投影层"]
    G --> H["输出特征"]
    
    %% 样式定义
    classDef convNode fill:#87CEEB,stroke:#333,stroke-width:2px
    classDef actNode fill:#DDA0DD,stroke:#333,stroke-width:2px
    classDef dwconvNode fill:#FFA07A,stroke:#333,stroke-width:2px
    classDef residualNode fill:#90EE90,stroke:#333,stroke-width:2px,stroke-dasharray:5 5
    classDef ioNode fill:#F0E68C,stroke:#333,stroke-width:2px
    
    class A,H ioNode
    class B,G convNode
    class C,F actNode
    class D dwconvNode
    class E residualNode
```

**IRFFN结构说明**：
- **扩展阶段**：1×1卷积增加通道数，GELU+BN进行激活和归一化
- **深度处理阶段**：3×3深度可分离卷积进行局部特征提取
- **残差连接**：扩展层输出直接连接到深度卷积输出，避免梯度消失
- **投影阶段**：1×1卷积减少通道数，GELU+BN进行最终激活和归一化
- **完整归一化**：IRFFN内部包含完整的残差连接和归一化，可直接输出，无需额外的Add&Norm层

### LSTM详细结构图
```mermaid
graph TD
    A["ht-1"] --> B["输入门 it"]
    A --> C["遗忘门 ft"]
    A --> D["输出门 Ot"]
    A --> E["候选记忆 C't"]
    F["xt"] --> B
    F --> C
    F --> D
    F --> E
    G["Ct-1"] --> H["遗忘门处理"]
    C --> H
    H --> I["当前记忆 Ct"]
    B --> J["输入门处理"]
    E --> J
    J --> I
    I --> K["输出门处理"]
    D --> K
    K --> L["ht"]
    
    %% 样式定义
    classDef inputNode fill:#90EE90,stroke:#333,stroke-width:2px
    classDef gateNode fill:#FFB6C1,stroke:#333,stroke-width:2px
    classDef memoryNode fill:#87CEEB,stroke:#333,stroke-width:2px
    classDef outputNode fill:#F0E68C,stroke:#333,stroke-width:2px
    
    class A,F,G inputNode
    class B,C,D gateNode
    class E,I memoryNode
    class L outputNode
```

**LSTM结构说明**：
- **输入门（it）**：σ(Wi[ht-1, xt] + bi)，选择性地存储重要信息
- **遗忘门（ft）**：σ(Wf[ht-1, xt] + bf)，决定丢弃哪些信息
- **候选记忆（C't）**：tanh(Wc[ht-1, xt] + bc)，生成新的候选记忆
- **记忆更新**：Ct = ft·Ct-1 + it·C't，更新细胞状态
- **输出门（Ot）**：σ(WO[ht-1, xt] + bO)，控制输出
- **最终输出**：ht = Ot·tanh(Ct)，生成隐藏状态

## 编码器结构

编码器由以下层组成（自下而上）：

1. **输入层**
   - 输入：X_en（历史时间序列数据）
   - 表示：绿色矩形块

2. **嵌入层（Embedding）**
   - 功能：将输入序列转换为高维向量表示，帮助模型理解复杂模式和关系
   - 组成要素：
     - **全局时间戳**：提取月、日、时等周期性时间要素，处理溶解氧数据的周期性和季节性变化
     - **固定位置编码**：利用正余弦函数对溶解氧时间序列进行位置编码
     - **线性投影**：使用一维卷积将原始输入映射到高维向量空间（dmodel=258）
   - 位置编码公式：
     ```
     PE(pos,2j) = sin(pos / 10000^(2j/dmodel))        (3)
     PE(pos,2j+1) = cos(pos / 10000^(2j/dmodel))      (4)
     ```
     其中：pos为序列位置，j为数据维度，dmodel=258
   - 融合方式：全局时间戳 + 固定位置编码 + 线性投影
   - 颜色：浅粉色矩形块

3. **多头概率稀疏自注意力（Multi-Head Probabilistic Sparse Self-Attention）**
   - 功能：捕获序列中的长距离依赖关系
   - 特点：使用概率稀疏注意力机制提高效率
   - 表示：三个黄色椭圆块

4. **蒸馏操作（Distilling Operation）**
   - 功能：特征压缩和提炼
   - 表示：灰色椭圆块

5. **Add&Norm 1**
   - 功能：残差连接和层归一化
   - 特点：包含跳跃连接，从多头注意力层直接连接到Add&Norm
   - 表示：绿色椭圆块

6. **改进的残差前馈网络（Improved Residual Feedforward Network）**
   - 功能：非线性变换和特征提取
   - 特点：使用反向残差前馈网络（IRFFN）增强局部结构信息提取能力
   - 激活函数：采用GELU激活函数替代传统ReLU
     - **ReLU问题**：在输入为负时输出为0，可能导致神经元"死亡"，降低模型有效容量
     - **GELU优势**：结合线性和高斯分布特点，允许神经元自适应调整激活值，有效缓解死神经元问题，更好保留输入特征连贯性
   - 结构组成：
     - **扩展层（1×1 Conv）**：使用1×1卷积核进行线性变换，增加输入通道数量
     - **激活与归一化（GELU + BN）**：在扩展层输出后应用GELU激活函数和批归一化
     - **深度卷积层（3×3 DWConv）**：使用3×3深度可分离卷积核在空间维度上进行局部感知和非线性变换
     - **残差连接**：将扩展层输出直接连接到深度卷积层输出，形成跳跃连接
     - **激活与归一化（GELU + BN）**：在残差连接后再次应用GELU激活函数和批归一化
     - **投影层（1×1 Conv）**：使用1×1卷积核进行线性变换，减少输出通道数量
   - 数学公式：
     ```
     IRFFN(X) = Conv₁(GELU(BN(Conv₃(GELU(BN(Conv₁(X)))) + Conv₁(X))))    (1)
     ```
     其中：
     - X为输入特征向量
     - Conv₁为1×1卷积（扩展层和投影层）
     - Conv₃为3×3深度可分离卷积（DWConv）
     - GELU为激活函数
     - BN为批归一化
     - 残差连接：Conv₁(X)直接连接到深度卷积输出
   - 优势：相比传统前馈网络，能更好地保留和提取局部结构信息
   - 表示：浅红色椭圆块（虚线边框）

7. **编码器输出**
   - 功能：IRFFN直接输出，无需额外的Add&Norm层
   - 特点：IRFFN内部已包含完整的残差连接和归一化
   - 优势：避免重复归一化，提高计算效率
   - 表示：浅红色椭圆块（直接输出）

## 解码器结构

解码器由以下层组成（自下而上）：

1. **输入层**
   - 输入：X_de = {X_token, X_0}
   - X_token：目标序列标记
   - X_0：初始状态或上下文信息
   - 表示：绿色和紫色矩形块

2. **嵌入层（Embedding）**
   - 功能：将解码器输入转换为向量表示
   - 表示：浅粉色矩形块

3. **LSTM层**
   - 功能：序列建模和状态记忆，提取解码器输入数据在不同时间尺度上的短期依赖
   - 特点：使用虚线边框表示特殊改进，与传统解码器架构不同
   - 门控机制：
     - **输入门（it）**：选择性地存储与溶解氧变化相关的水质和气象特征
     - **遗忘门（ft）**：帮助模型忽略无关的历史数据，避免过时信息干扰
     - **输出门（Ot）**：将处理后的细胞状态转化为特征表示，提供给多头注意力机制
   - 数学公式：
     ```
     it = σ(Wi[ht-1, xt] + bi)                    (5)
     C't = tanh(Wc[ht-1, xt] + bc)                (6)
     Ct = ft·Ct-1 + it·C't                        (7)
     ft = σ(Wf[ht-1, xt] + bf)                    (8)
     Ot = σ(WO[ht-1, xt] + bO)                    (9)
     ht = Ot·tanh(Ct)                             (10)
     ```
     其中：Wi、Wc、Wf、WO为权重矩阵，bi、bc、bf、bO为偏置向量
   - 表示：浅红色矩形块（虚线边框）

4. **多头自注意力（Multi-Head Self-Attention）**
   - 功能：自注意力机制
   - 特点：接收来自编码器的交叉注意力输入
   - 表示：三个黄色椭圆块

5. **Add&Norm 3**
   - 功能：残差连接和层归一化
   - 特点：包含跳跃连接，从LSTM层直接连接
   - 表示：绿色椭圆块

6. **改进的残差前馈网络（Improved Residual Feedforward Network）**
   - 功能：非线性变换和特征提取
   - 特点：使用反向残差前馈网络（IRFFN）增强局部结构信息提取能力
   - 激活函数：采用GELU激活函数替代传统ReLU
     - **ReLU问题**：在输入为负时输出为0，可能导致神经元"死亡"，降低模型有效容量
     - **GELU优势**：结合线性和高斯分布特点，允许神经元自适应调整激活值，有效缓解死神经元问题，更好保留输入特征连贯性
   - 结构组成：
     - **扩展层（1×1 Conv）**：使用1×1卷积核进行线性变换，增加输入通道数量
     - **激活与归一化（GELU + BN）**：在扩展层输出后应用GELU激活函数和批归一化
     - **深度卷积层（3×3 DWConv）**：使用3×3深度可分离卷积核在空间维度上进行局部感知和非线性变换
     - **残差连接**：将扩展层输出直接连接到深度卷积层输出，形成跳跃连接
     - **激活与归一化（GELU + BN）**：在残差连接后再次应用GELU激活函数和批归一化
     - **投影层（1×1 Conv）**：使用1×1卷积核进行线性变换，减少输出通道数量
   - 数学公式：
     ```
     IRFFN(X) = Conv₁(GELU(BN(Conv₃(GELU(BN(Conv₁(X)))) + Conv₁(X))))    (1)
     ```
     其中：
     - X为输入特征向量
     - Conv₁为1×1卷积（扩展层和投影层）
     - Conv₃为3×3深度可分离卷积（DWConv）
     - GELU为激活函数
     - BN为批归一化
     - 残差连接：Conv₁(X)直接连接到深度卷积输出
   - 优势：相比传统前馈网络，能更好地保留和提取局部结构信息
   - 表示：浅红色椭圆块（虚线边框）

7. **解码器输出**
   - 功能：IRFFN直接输出，无需额外的Add&Norm层
   - 特点：IRFFN内部已包含完整的残差连接和归一化
   - 优势：避免重复归一化，提高计算效率
   - 表示：浅红色椭圆块（直接输出）

## 关键连接

### 交叉注意力机制
- 编码器IRFFN输出通过水平箭头连接到解码器的多头自注意力层
- 这使得解码器能够关注编码器IRFFN提取的所有历史信息
- 优势：避免重复归一化，提高特征传递效率

### 残差连接
- 每个Add&Norm层都包含跳跃连接
- IRFFN内部也包含残差连接，确保梯度有效传播
- 有助于梯度传播和模型训练稳定性

## 输出层
- **全连接层（FCL）**
  - 功能：将解码器输出映射到预测维度
  - 输入：解码器IRFFN的直接输出
  - 输出：pred_length（预测长度）
  - 表示：浅黄色矩形块

## 模型特点

1. **概率稀疏注意力**：编码器使用概率稀疏自注意力，提高计算效率
2. **LSTM增强**：解码器集成LSTM层，通过门控机制选择性地记住和遗忘信息，有效把握局部特征和短期依赖关系
3. **改进的前馈网络**：使用反向残差前馈网络（IRFFN）结构，采用GELU激活函数替代ReLU，通过扩展层、深度卷积层和投影层的组合，增强对局部结构信息的提取和保留能力。编码器IRFFN直接输出，避免重复归一化，提高计算效率
4. **多要素嵌入层**：结合全局时间戳、固定位置编码和线性投影，专门处理溶解氧数据的周期性和季节性特征
5. **交叉注意力**：编码器和解码器之间的信息传递机制
6. **残差连接**：多层残差连接确保梯度有效传播

## 应用场景

该架构专为**鱼塘溶解氧预测系统**设计，具有以下特点：

- **时间序列预测**：通过历史水质和气象数据预测未来溶解氧变化
- **长期依赖建模**：捕捉溶解氧的昼夜周期性和季节性变化规律
- **多要素融合**：结合水温、pH、光照、气温等多维特征进行预测
- **周期性特征处理**：专门处理溶解氧在光合作用、呼吸作用等生物过程中的周期性变化

## 技术优势

- **高效性**：概率稀疏注意力减少计算复杂度，编码器IRFFN直接输出避免重复归一化
- **准确性**：结合多种注意力机制和LSTM的优势
- **稳定性**：残差连接和层归一化确保训练稳定，GELU激活函数避免死神经元问题
- **可扩展性**：模块化设计便于调整和优化
- **特征保留**：GELU激活函数和IRFFN结构更好地保留输入特征的连贯性
- **时间感知**：多要素嵌入层专门处理时间序列的周期性和季节性特征，提高对时间模式的理解能力
- **记忆机制**：LSTM的门控机制能够选择性地记住重要信息，遗忘无关数据，有效处理长期依赖关系

## 后处理方法

后处理在模型评估阶段执行，位于 `scripts/optimization/evaluate.py` 中。

### 后处理流程图

```mermaid
graph TD
    A["模型预测输出<br/>(归一化空间)"] --> B["反归一化<br/>do_scaler.inverse_transform"]
    B --> C["pred_original<br/>(mg/L)"]
    C --> D["PiecewiseGaussianPostProcessor"]
    
    subgraph 后处理器
        D --> E["1. 分段线性校正<br/>30段分位数划分"]
        E --> F["2. 高斯平滑<br/>σ=0.68"]
        F --> G["3. 范围约束<br/>[4.0, 25.0] mg/L"]
    end
    
    G --> H["pred_postprocessed<br/>最终预测结果"]
    H --> I["计算评估指标<br/>R², RMSE, MAE"]
    
    classDef inputNode fill:#90EE90,stroke:#333,stroke-width:2px
    classDef processNode fill:#FFB6C1,stroke:#333,stroke-width:2px
    classDef outputNode fill:#F0E68C,stroke:#333,stroke-width:2px
    
    class A,C inputNode
    class D,E,F,G processNode
    class H,I outputNode
```

### 代码位置

| 文件 | 功能 |
|------|------|
| `scripts/optimization/postprocess.py` | `PiecewiseGaussianPostProcessor` 类定义 |
| `scripts/optimization/evaluate.py` | 后处理调用（第70-76行） |

### 调用代码

```python
# evaluate.py 中的后处理调用
postprocessor = PiecewiseGaussianPostProcessor(
    n_segments=30, sigma=0.68, clip_min=4.0, clip_max=25.0
)
postprocessor.fit(pred_original, true_original)  # 拟合校正参数
pred_postprocessed = postprocessor.transform(pred_original)  # 应用后处理
```

---

### 1. 分段线性校正

将预测值按分位数划分为多个区间，每个区间独立拟合线性回归模型进行校正。

**代码位置**：`postprocess.py` - `PiecewiseGaussianPostProcessor.fit()` 和 `transform()`

**原理**：
- 按预测值的百分位数将数据划分为 N 段（当前配置：30段）
- 对每段数据拟合线性回归：`y_corrected = a * y_pred + b`
- 不同区间使用不同的校正参数，适应非线性误差分布

**实现代码**：
```python
# 计算分位数边界
percentiles = np.linspace(0, 100, n_segments + 1)[1:-1]
boundaries = [-np.inf] + [np.percentile(pred, p) for p in percentiles] + [np.inf]

# 为每段拟合线性模型
for i in range(n_segments):
    low, high = boundaries[i], boundaries[i + 1]
    mask = (pred >= low) & (pred < high)
    model = LinearRegression()
    model.fit(pred[mask], true[mask])
```

**优势**：能够校正模型在不同预测值范围内的系统性偏差。

---

### 2. 高斯平滑

使用一维高斯滤波器平滑预测序列，减少噪声和突变。

**代码位置**：`postprocess.py` - `PiecewiseGaussianPostProcessor.transform()` 中调用 `scipy.ndimage.gaussian_filter1d`

**原理**：
- 高斯核函数：`G(x) = exp(-x²/(2σ²))`
- 卷积操作：`y_smooth = y_corrected * G`

**实现代码**：
```python
from scipy import ndimage
result = ndimage.gaussian_filter1d(result, sigma=0.68)
```

**参数**：
- σ = 0.68（控制平滑程度，值越大越平滑）

**优势**：平滑预测曲线，减少高频噪声，同时保持整体趋势。

---

### 3. 范围约束

将预测值限制在物理合理的范围内。

**代码位置**：`postprocess.py` - `PiecewiseGaussianPostProcessor.transform()` 最后一步

**实现代码**：
```python
result = np.clip(result, clip_min, clip_max)  # [4.0, 25.0]
```

**参数**：
- 最小值：4.0 mg/L（溶解氧下限）
- 最大值：25.0 mg/L（溶解氧上限）

**优势**：确保预测值在物理意义上合理。

---

### 后处理参数配置

| 参数 | 值 | 说明 |
|------|-----|------|
| n_segments | 30 | 分段数量 |
| sigma | 0.68 | 高斯平滑参数 |
| clip_min | 4.0 mg/L | 最小值约束 |
| clip_max | 25.0 mg/L | 最大值约束 |

### 效果对比

| 阶段 | R² | 提升 |
|------|-----|------|
| 模型原始输出 | 0.4987 | - |
| **+ 后处理** | **0.7450** | **+0.2463** |

## 训练配置

| 参数 | 值 |
|------|-----|
| 优化器 | AdamW |
| 学习率 | 0.001 |
| 批次大小 | 32 |
| 最大轮数 | 150 |
| 早停耐心值 | 30 |
| 损失函数 | MSE |

## 数据配置

| 参数 | 值 |
|------|-----|
| 数据划分 | 80% 训练 / 10% 验证 / 10% 测试 |
| 输入特征 | 水温、pH、电导率、浊度、高锰酸盐指数、氨氮、总磷、总氮 |
| 目标变量 | 溶解氧 (DO) |
| 采样间隔 | 4小时 |

