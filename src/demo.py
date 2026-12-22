"""两份自编模拟材料，只演示检索流程，不代表真实论文或研究结果。"""
import pymupdf


def demo_papers():
    docs = [
        ("示例 A · 阻抗与健康状态.pdf", "china-s", [
            ("实验方法", "本示例使用电化学阻抗谱（EIS）估计电池健康状态（SOH）。"
             "在温度稳定后采集阻抗，提取高频欧姆电阻和中频电荷转移电阻两项输入特征。"
             "回归方法采用高斯过程回归（GPR），输出为当前容量与额定容量的比值。"),
            ("数据划分", "训练集与测试集按电芯编号划分。同一个电芯的所有循环仅出现在一组中。"
             "实验使用平均绝对误差评价预测效果。样本数量和具体误差未在示例中给出。"),
        ]),
        ("Demo B · Battery ageing.pdf", "helv", [
            ("Battery health estimation", "The battery state of health (SOH) is predicted using a long "
             "short-term memory network (LSTM). The model takes the charging voltage curve and the "
             "charging current sequence as inputs. No impedance measurements are required."),
            ("Validation and data split", "The first 70 percent of cycles from each cell are used for training. "
             "The remaining cycles are held out for testing. Prediction error is measured using root "
             "mean squared error (RMSE). This split does not test generalization to unseen cells."),
        ]),
    ]
    for filename, font, sections in docs:
        with pymupdf.open() as doc:
            for i, (heading, body) in enumerate(sections, 1):
                page = doc.new_page(width=595, height=842)
                page.insert_text((55, 65), "PAPER RAG     /     SYNTHETIC EXAMPLE     /     0" + str(i),
                                 fontsize=10, color=(0.07, 0.4, 0.33))
                page.insert_text((55, 130), heading, fontname=font, fontsize=22)
                page.insert_textbox((55, 170, 540, 700), body, fontsize=14, fontname=font, lineheight=1.65)
                page.insert_text((55, 785), "For demonstration only. Not a published study.", fontsize=10)
            yield filename, doc.tobytes(deflate=True, no_new_id=True)
