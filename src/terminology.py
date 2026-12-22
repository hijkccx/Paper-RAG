"""可编辑的中英文术语表。每行是一组同义表达，无需重新建立论文索引。"""
import re

TERMS = [
    ("电化学阻抗谱", "electrochemical impedance spectroscopy", "EIS", "阻抗谱"),
    ("阻抗", "impedance"),
    ("欧姆电阻", "ohmic resistance"),
    ("电荷转移电阻", "charge transfer resistance", "charge-transfer resistance"),
    ("电池健康状态", "battery state of health", "状态健康度", "健康状态", "SOH", "state of health"),
    ("剩余使用寿命", "remaining useful life", "RUL", "剩余寿命"),
    ("荷电状态", "state of charge", "SOC"),
    ("电池", "battery", "batteries"),
    ("电芯", "cell", "cells"),
    ("容量", "capacity"),
    ("充电", "charging", "charge curve"),
    ("放电", "discharge", "discharging"),
    ("电压", "voltage"),
    ("电流", "current"),
    ("温度", "temperature"),
    ("循环", "cycles", "cycle"),
    ("高斯过程回归", "Gaussian process regression", "GPR", "高斯过程"),
    ("长短期记忆网络", "long short-term memory", "LSTM"),
    ("卷积神经网络", "convolutional neural network", "CNN"),
    ("支持向量机", "support vector machine", "SVM"),
    ("机器学习", "machine learning", "ML"),
    ("滤波", "filtering", "filter", "filters"),
    ("专家", "expert", "experts", "子网络", "分支"),
    ("门控", "gating", "gate network", "路由"),
    ("工况", "operating conditions", "operating condition"),
    ("健康因子", "health indicator", "health indicators", "HI"),
    ("机理特征", "mechanistic features", "机理参数", "mechanistic parameters"),
    ("统计特征", "statistical features", "统计量", "statistics"),
    ("校正模型", "correction model"),
    ("补偿模型", "compensation model"),
    ("输入特征", "input features", "特征", "features", "inputs", "输入", "input"),
    ("数据划分", "data split", "数据集划分", "split", "splits"),
    ("划分", "partition", "分组", "分为", "分成", "拆分", "区间", "间隔", "grouped", "divided"),
    ("选择", "selection", "select", "choose", "选取", "激活", "路由"),
    ("训练集", "training set", "training", "训练数据"),
    ("验证集", "validation set", "validation data"),
    ("测试集", "test set", "testing", "held out", "测试数据"),
    ("平均绝对误差", "mean absolute error", "MAE"),
    ("平均绝对百分比误差", "mean absolute percentage error", "MAPE"),
    ("决定系数", "coefficient of determination", "R²", "R2"),
    ("均方根误差", "root mean squared error", "RMSE"),
    ("评价指标", "evaluation metrics", "评价方法", "metric", "metrics"),
    ("比较", "comparison", "对比", "相比", "相较", "基线", "对照", "compared", "baseline", "versus"),
    ("降低", "reduction", "下降", "降至", "降幅", "reduced", "reducing", "decrease"),
]


def matches(text, terms):
    return any((re.search(r"(?<![a-z])" + re.escape(t) + r"(?![a-z])", text, re.I)
                if t.isascii() else t in text) for t in terms)


def concepts(query):
    # 简短选择类追问通常不再重复上一轮中的候选项名称。
    if re.search(r"(?:选|用|取|走)(?:其中的?)?哪(?!些)|如何选|怎么选|\bwhich (?:one|of)\b", query, re.I):
        query += " 选择"
    groups = [row for row in TERMS if matches(query, row)]
    for number in re.findall(r"\d+(?:\.\d+)?\s*[%％]", query):
        value = re.sub(r"\s*[%％]", "", number)
        groups.append((value + "%", value + " percent", value + " %", value + "％"))
    return groups[:10]


def translate_terms(query, groups):
    """只转换已知术语，不将整篇论文或检索问题发给外部翻译服务。"""
    target = 1 if re.search(r"[\u3400-\u9fff]", query) else 0
    return " ".join(row[target] for row in groups)
