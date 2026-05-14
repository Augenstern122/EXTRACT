import fitz
from paddleocr import PaddleOCR
import re
import numpy as np
import cv2
import os

print("正在初始化 OCR 模型，请稍候...")
ocr = PaddleOCR(use_angle_cls=False, lang="ch", show_log=False, use_gpu=False)

def classify_text(text):
    """智能分析文本片段，分类为代号或名称"""
    text = text.strip()
    if len(text) < 2: return None

    # 规则0: 过滤无用特征（纯数字、线径颜色、图框落款签名等）
    if re.match(r'^[\d\.\s]+$', text): return None
    if re.match(r'^[A-Z]/[A-Z]$', text): return None
    exclude_words = ['图号', '比例', '日期', '签名', '更改', '颜色', '设计', '审核', '共页', '王伟', '苏朋军', '刘全胜',
                     '李国辉', '周金山']
    if any(w in text for w in exclude_words): return None

    # 规则1: 精准匹配电气代号
    # 涵盖: F(保险), K(继电器), X/J/C(连接器插头), S(开关), M(电机), B(传感器)
    # 例如: X185226-1, K12, F4, M1, CAN-H
    designator_pattern = re.compile(r'^([KFXJCSMBE]\d{1,6}(?:-\d{1,3})?|CAN-[HL]|ECU)$', re.IGNORECASE)
    if designator_pattern.match(text):
        return ("元器件代号", text.upper())

    # 规则2: 提取元器件中文名称
    component_keywords = [
        "继电器", "传感器", "开关", "电机", "控制单元", "ECU", "ABS",
        "仪表", "模块", "阀", "电源", "灯", "加热器", "喇叭", "总成",
        "诊断接口", "接收器", "控制器", "保险", "熔断器", "执行器",
        "电阻", "插接器", "网关", "雷达", "探头", "摄像头"
    ]
    for kw in component_keywords:
        if kw in text:
            if len(text) < 25:
                # 清除开头可能带有的排针号序号 (如 "12. 启动继电器" -> "启动继电器")
                clean_text = re.sub(r'^[\d\s\-\.\*]+', '', text)
                return ("元器件名称", clean_text)

    return None


def extract_components_from_pdf(pdf_path, output_txt_path):
    print(f"正在读取 PDF 文件: {pdf_path}")
    doc = fitz.open(pdf_path)
    all_components = {}
    ZOOM_FACTOR = 4.0
    TILE_SIZE = 2000  # 切块大小
    OVERLAP = 300  # 切块重叠区域（防止元器件名字刚好被切成两半）

    for i in range(len(doc)):
        page = doc[i]
        print(f"  -> 正在扫描第 {i + 1} 页")

        # 1. 内存渲染超高清大图
        mat = fitz.Matrix(ZOOM_FACTOR, ZOOM_FACTOR)
        pix = page.get_pixmap(matrix=mat, alpha=False)

        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        if pix.n == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        elif pix.n == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)

        H, W, _ = img_array.shape
        page_designators = set()
        page_names = set()

        # 2. 核心：切片循环扫描
        for y in range(0, H, TILE_SIZE - OVERLAP):
            for x in range(0, W, TILE_SIZE - OVERLAP):
                # 计算当前切片的边界
                y_end = min(H, y + TILE_SIZE)
                x_end = min(W, x + TILE_SIZE)
                tile = img_array[y:y_end, x:x_end]

                # 如果这个切块的最暗像素都大于240（说明是一张纯白纸块，没有黑线和黑字），直接跳过
                if tile.min() > 240:
                    continue

                # 给 OCR 进行精准识别
                result = ocr.ocr(tile, cls=False)

                if result and result[0]:
                    for line in result[0]:
                        text = line[1][0]
                        confidence = line[1][1]

                        if confidence < 0.7: continue

                        classification = classify_text(text)
                        if classification:
                            category, clean_text = classification
                            if category == "元器件代号":
                                page_designators.add(clean_text)
                            elif category == "元器件名称":
                                page_names.add(clean_text)

        all_components[f"第 {i + 1} 页"] = {
            "代号": sorted(list(page_designators)),
            "名称": sorted(list(page_names))
        }
        print(f"[完成]{len(page_designators)} 个代号, {len(page_names)} 个名称")

    doc.close()

    # 3. 写入最终报告
    print(f"\n正在生成报告至 {output_txt_path}")
    with open(output_txt_path, 'w', encoding='utf-8') as f:
        f.write("========== 汽车电路图元器件终极提取报告 ==========\n\n")
        for page, data in all_components.items():
            f.write(f"【 {page} 】\n")

            f.write(f"  元器件中文名称 (共 {len(data['名称'])} 项):\n")
            if data['名称']:
                for name in data['名称']: f.write(f"    - {name}\n")
            else:
                f.write("    (无)\n")

            f.write(f"\n 代号 (共 {len(data['代号'])} 项):\n")
            if data['代号']:
                for desig in data['代号']: f.write(f"    - {desig}\n")
            else:
                f.write("    (无)\n")

            f.write("\n" + "=" * 50 + "\n\n")

    print("报告保存成功")

if __name__ == "__main__":
    pdf_filename = "yiqi.pdf"
    output_filename = "result.txt"

    if os.path.exists(pdf_filename):
        extract_components_from_pdf(pdf_filename, output_filename)
    else:
        print(f"错误: 找不到文件 '{pdf_filename}'，请检查文件路径！")


