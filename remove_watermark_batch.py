#!/usr/bin/env python3
"""
PDF水印去除工具 - 分批保存版本（适合大文件）
边处理边保存，避免内存问题
"""

import fitz  # PyMuPDF
import numpy as np
import cv2
import argparse
import os
import sys
import time


class BatchWatermarkRemover:
    """分批保存水印去除器"""

    def __init__(self, dpi=200, min_gray=150, max_gray=200, batch_size=50):
        """
        初始化
        :param dpi: 渲染DPI
        :param min_gray: 最小灰度值
        :param max_gray: 最大灰度值
        :param batch_size: 每批处理的页数
        """
        self.dpi = dpi
        self.min_gray = min_gray
        self.max_gray = max_gray
        self.batch_size = batch_size
        self.zoom = dpi / 72

    def remove_watermark_from_page(self, page: fitz.Page) -> bool:
        """
        从单页中去除水印
        :param page: PyMuPDF Page对象
        :return: 是否成功处理
        """
        # 将页面渲染为高分辨率图像
        mat = fitz.Matrix(self.zoom, self.zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)

        # 转为OpenCV格式
        img_data = pix.tobytes("png")
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return False

        # 转灰度
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 创建mask：只删除指定灰度范围内的像素
        mask = (gray >= self.min_gray) & (gray <= self.max_gray)

        # 创建结果图像
        result = img.copy()

        # 将指定范围内的像素设为白色
        result[mask] = [255, 255, 255]

        # 将清理后的图像放回PDF页面
        page.clean_contents()

        img_bytes = cv2.imencode('.png', result)[1].tobytes()
        rect = page.rect
        page.insert_image(rect, stream=img_bytes)

        return True

    def process_pdf(self, input_path: str, output_path: str):
        """
        分批处理整个PDF文件
        :param input_path: 输入PDF路径
        :param output_path: 输出PDF路径
        """
        print(f"\n{'='*60}")
        print(f"PDF 水印去除工具 - 分批保存版本")
        print(f"{'='*60}\n")
        print(f"输入文件: {input_path}")
        print(f"输出文件: {output_path}")
        print(f"渲染DPI: {self.dpi}")
        print(f"删除灰度范围: {self.min_gray} - {self.max_gray}")
        print(f"每批处理: {self.batch_size} 页")
        print(f"\n开始处理...\n")

        start_time = time.time()

        try:
            # 打开原始PDF
            input_doc = fitz.open(input_path)
            total_pages = len(input_doc)

            # 创建新的PDF用于输出
            output_doc = fitz.open()

            processed_count = 0

            # 分批处理
            for batch_start in range(0, total_pages, self.batch_size):
                batch_end = min(batch_start + self.batch_size, total_pages)
                batch_num = batch_start // self.batch_size + 1
                total_batches = (total_pages + self.batch_size - 1) // self.batch_size

                print(f"批次 {batch_num}/{total_batches} (页 {batch_start + 1}-{batch_end})...")

                # 处理当前批次
                for page_num in range(batch_start, batch_end):
                    # 从输入文档获取页面
                    page = input_doc[page_num]

                    # 渲染页面为图像
                    mat = fitz.Matrix(self.zoom, self.zoom)
                    pix = page.get_pixmap(matrix=mat, alpha=False)

                    # 转为OpenCV格式
                    img_data = pix.tobytes("png")
                    nparr = np.frombuffer(img_data, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                    # 处理图像（删除水印）
                    if img is not None:
                        # 转灰度
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                        # 检测彩色像素：R、G、B差异较大的像素
                        # 分离BGR通道
                        b, g, r = cv2.split(img)

                        # 计算RGB最大值和最小值的差异
                        rgb_max = np.maximum(np.maximum(r, g), b)
                        rgb_min = np.minimum(np.minimum(r, g), b)
                        rgb_diff = rgb_max - rgb_min

                        # 创建mask：
                        # 1. 必须是灰色（RGB差异<30）
                        # 2. 灰度值在指定范围内
                        is_gray = rgb_diff < 30  # RGB差异小于30认为是灰色
                        is_target_gray = (gray >= self.min_gray) & (gray <= self.max_gray)

                        # 只删除灰色且在目标范围内的像素
                        mask = is_gray & is_target_gray

                        # 保留彩色像素和不在目标范围内的灰色像素
                        result = img.copy()
                        result[mask] = [255, 255, 255]

                        # 创建新页面并插入处理后的图像
                        new_page = output_doc.new_page(
                            width=page.rect.width,
                            height=page.rect.height
                        )

                        img_bytes = cv2.imencode('.png', result)[1].tobytes()
                        new_page.insert_image(new_page.rect, stream=img_bytes)

                    processed_count += 1

                # 每批处理后保存一次（增量保存）
                print(f"  保存进度...")
                output_doc.save(output_path, garbage=4, deflate=True)

                # 显示进度
                progress = int(processed_count / total_pages * 100)
                elapsed = time.time() - start_time
                speed = processed_count / elapsed if elapsed > 0 else 0
                eta = (total_pages - processed_count) / speed if speed > 0 else 0

                print(f"  进度: {progress}% | 速度: {speed:.1f} 页/秒 | 预计剩余: {eta/60:.1f} 分钟\n")

            input_doc.close()
            output_doc.close()

            elapsed_time = time.time() - start_time

            print(f"{'='*60}")
            print(f"处理完成！")
            print(f"{'='*60}")
            print(f"总页数: {total_pages}")
            print(f"处理时间: {elapsed_time/60:.2f} 分钟")
            print(f"平均速度: {total_pages/elapsed_time:.1f} 页/秒")
            print(f"输出文件: {output_path}")

            # 验证输出文件
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                print(f"文件大小: {file_size / (1024*1024):.2f} MB")

            print(f"{'='*60}\n")

            return True

        except Exception as e:
            print(f"\n错误: {e}")
            import traceback
            traceback.print_exc()

            # 尝试保存已处理的内容
            try:
                if 'output_doc' in locals():
                    output_doc.save(output_path, garbage=4, deflate=True)
                    output_doc.close()
                    print(f"\n已保存部分结果到: {output_path}")
            except:
                pass

            return False


def main():
    parser = argparse.ArgumentParser(
        description='PDF水印去除工具 - 分批保存版本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python %(prog)s input.pdf                          # 默认设置
  python %(prog)s input.pdf --batch-size 100         # 每批100页
  python %(prog)s input.pdf --min 150 --max 200      # 自定义灰度范围

说明:
  此版本边处理边保存，适合大文件（如980页）。
  每处理一批页面就保存一次，避免内存问题。
        """
    )

    parser.add_argument('input', help='输入PDF文件路径')
    parser.add_argument('-o', '--output', help='输出PDF文件路径')
    parser.add_argument('--dpi', type=int, default=200,
                        help='渲染DPI（默认200）')
    parser.add_argument('--min', type=int, default=150,
                        help='最小灰度值（默认150）')
    parser.add_argument('--max', type=int, default=200,
                        help='最大灰度值（默认200）')
    parser.add_argument('--batch-size', type=int, default=50,
                        help='每批处理的页数（默认50，越小越安全但越慢）')

    args = parser.parse_args()

    # 验证参数
    if args.min >= args.max:
        print(f"错误: --min ({args.min}) 必须小于 --max ({args.max})")
        sys.exit(1)

    # 生成输出路径
    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_cleaned{ext}"

    # 检查输入文件是否存在
    if not os.path.exists(args.input):
        print(f"错误: 输入文件不存在: {args.input}")
        sys.exit(1)

    # 处理PDF
    remover = BatchWatermarkRemover(
        dpi=args.dpi,
        min_gray=args.min,
        max_gray=args.max,
        batch_size=args.batch_size
    )
    success = remover.process_pdf(args.input, args.output)

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
