import math
from ultralytics import YOLO
import cv2
import numpy as np
import socket
import time
import struct
import os

# 机器人配置
HOST = '192.168.1.2'  # 机器人IP地址
PORT = 30003

# 基础结果路径
BASE_RESULTS_DIR = r'D:\ultralytics-8.3.25\URRjianyicaozuo20251204\Disturbance'

# 初始化机器人连接
robot = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
robot.connect((HOST, PORT))


def get_current_tcp():
    """获取当前TCP位置"""
    tcp_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp_socket.connect((HOST, PORT))
    data = tcp_socket.recv(1108)
    position = struct.unpack('!6d', data[444:492])
    tcp_socket.close()
    return np.asarray(position)


def move_to_tcp(target_tcp):
    """移动到目标TCP位置"""
    tool_acc = 1.8  # 加速度
    tool_vel = 2  # 速度
    tool_pos_tolerance = [0.001, 0.001, 0.001, 0.05, 0.05, 0.05]

    tcp_command = "movel(p[%f,%f,%f,%f,%f,%f],a=%f,v=%f,t=0,r=0)\n" % (
        target_tcp[0], target_tcp[1], target_tcp[2],
        target_tcp[3], target_tcp[4], target_tcp[5],
        tool_acc, tool_vel)

    tcp_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp_socket.connect((HOST, PORT))
    tcp_socket.send(str.encode(tcp_command))
    tcp_socket.close()

    # 等待机器人到达目标位置
    actual_pos = get_current_tcp()
    while not all([np.abs(actual_pos[j] - target_tcp[j]) < tool_pos_tolerance[j] for j in range(3)]):
        actual_pos = get_current_tcp()
        time.sleep(0.01)


def capture_image(save_path):
    """捕获并保存图像"""
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise Exception("无法打开摄像头")

    ret, frame = cap.read()
    if not ret:
        raise Exception("无法读取帧")

    cv2.imwrite(save_path, frame)
    cap.release()
    return True


def get_detection_count():
    """从文件读取检测次数，如果文件不存在则从1开始"""
    count_file = os.path.join(BASE_RESULTS_DIR, "detection_count.txt")
    if os.path.exists(count_file):
        try:
            with open(count_file, 'r') as f:
                return int(f.read().strip())
        except:
            return 1
    else:
        return 1


def save_detection_count(count):
    """保存检测次数到文件"""
    count_file = os.path.join(BASE_RESULTS_DIR, "detection_count.txt")
    os.makedirs(os.path.dirname(count_file), exist_ok=True)
    with open(count_file, 'w') as f:
        f.write(str(count))


def get_current_results_dir():
    """获取当前检测的结果文件夹路径"""
    current_count = get_detection_count()
    results_dir = os.path.join(BASE_RESULTS_DIR, f"D_{current_count}")
    os.makedirs(results_dir, exist_ok=True)
    return results_dir, current_count


def increment_detection_count():
    """增加检测计数并保存"""
    current_count = get_detection_count()
    new_count = current_count + 1
    save_detection_count(new_count)
    return new_count


def add_transparent_black_background(image, x, y, width, height, alpha=0.5):
    """在图像上添加半透明黑色背景"""
    # 创建黑色矩形
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (0, 0, 0), -1)

    # 添加透明度
    image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
    return image


def detect_stem_and_get_coordinates(image_path, model_path, results_dir):
    """检测stem并获取检测框的四个定位像素坐标值和中心坐标，保存带检测框的图像"""
    # 加载模型
    model = YOLO(model_path)

    # 进行预测
    results = model(image_path)

    # 读取原始图像
    image = cv2.imread(image_path)
    h, w = image.shape[:2]

    detection_data = []  # 存储每个检测框的完整数据
    center_coordinates = []  # 存储中心坐标用于左上角显示

    # 绘制检测结果并计算坐标
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for idx, box in enumerate(boxes):
                # 获取边界框坐标和类别
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())

                # 只处理stem类别的检测框
                if model.names[cls] == 'stem':
                    # 转换为整数坐标
                    x1_int, y1_int, x2_int, y2_int = int(x1), int(y1), int(x2), int(y2)

                    # 计算中心坐标
                    center_x = int((x1_int + x2_int) / 2)
                    center_y = int((y1_int + y2_int) / 2)

                    # 存储中心坐标用于左上角显示
                    center_coordinates.append((center_x, center_y, conf))

                    # 计算宽度和高度
                    width = x2_int - x1_int
                    height = y2_int - y1_int

                    # 存储检测框数据
                    detection_data.append({
                        'box_coords': (x1_int, y1_int, x2_int, y2_int),
                        'center_coords': (center_x, center_y),
                        'confidence': conf,
                        'width': width,
                        'height': height,
                        'index': idx + 1
                    })

                    # 绘制边界框
                    cv2.rectangle(image, (x1_int, y1_int), (x2_int, y2_int), (0, 255, 0), 2)

                    # 绘制四个角点
                    corner_radius = 4
                    cv2.circle(image, (x1_int, y1_int), corner_radius, (0, 0, 255), -1)  # 左上角 - 红色
                    cv2.circle(image, (x2_int, y1_int), corner_radius, (255, 0, 0), -1)  # 右上角 - 蓝色
                    cv2.circle(image, (x1_int, y2_int), corner_radius, (255, 255, 0), -1)  # 左下角 - 青色
                    cv2.circle(image, (x2_int, y2_int), corner_radius, (0, 255, 255), -1)  # 右下角 - 黄色

                    # 绘制中心点
                    cv2.circle(image, (center_x, center_y), 5, (255, 0, 255), -1)  # 中心点 - 紫色

                    # 在检测框上方添加置信度标签
                    conf_label = f"stem {conf:.3f}"
                    cv2.putText(image, conf_label, (x1_int, y1_int - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # 在检测框下方添加坐标信息
                    coord_label = f"({x1_int},{y1_int})-({x2_int},{y2_int})"
                    cv2.putText(image, coord_label, (x1_int, y2_int + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # 在图像左上角标注所有检测框的中心坐标（50%透明黑色背景）
    if detection_data:
        # 计算需要显示多少行文本
        num_boxes = len(detection_data)

        # 设置文本参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        text_margin = 10
        line_height = 25

        # 计算背景区域大小
        # 获取最长文本的长度
        max_text_length = 0
        for i, data in enumerate(detection_data):
            center_x, center_y = data['center_coords']
            text = f"Center:({center_x},{center_y})"
            text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
            max_text_length = max(max_text_length, text_size[0])

        # 计算背景区域
        bg_width = max_text_length + 2 * text_margin
        bg_height = num_boxes * line_height + 2 * text_margin
        bg_x = 10
        bg_y = 10

        # 添加半透明黑色背景
        image = add_transparent_black_background(image, bg_x, bg_y, bg_width, bg_height, alpha=0.5)

        # 在背景上绘制中心坐标文本
        for i, data in enumerate(detection_data):
            center_x, center_y = data['center_coords']
            text = f"Center:({center_x},{center_y})"

            # 计算文本位置
            text_x = bg_x + text_margin
            text_y = bg_y + text_margin + (i + 1) * line_height - 5

            # 绘制白色文本
            cv2.putText(image, text, (text_x, text_y),
                        font, font_scale, (255, 255, 255), font_thickness)

    # 保存结果
    stem_result_path = os.path.join(results_dir, "stem_detection_result.jpg")
    cv2.imwrite(stem_result_path, image)
    print(f"Stem检测结果已保存: {stem_result_path}")

    return stem_result_path, detection_data


def save_coordinates_to_file(detection_data, results_dir):
    """将所有坐标信息保存到文本文件"""
    if not detection_data:
        print("未检测到茎部")
        return None

    coord_file = os.path.join(results_dir, "stem_coordinates.txt")
    with open(coord_file, 'w', encoding='utf-8') as f:
        f.write("茎部检测框坐标信息:\n")
        f.write("=" * 60 + "\n\n")

        for i, data in enumerate(detection_data, 1):
            x1, y1, x2, y2 = data['box_coords']
            center_x, center_y = data['center_coords']
            conf = data['confidence']
            width = data['width']
            height = data['height']

            f.write(f"检测框 {i}:\n")
            f.write(f"  置信度: {conf:.3f}\n")
            f.write(f"  左上角坐标: ({x1}, {y1})\n")
            f.write(f"  右上角坐标: ({x2}, {y1})\n")
            f.write(f"  左下角坐标: ({x1}, {y2})\n")
            f.write(f"  右下角坐标: ({x2}, {y2})\n")
            f.write(f"  中心坐标: ({center_x}, {center_y})\n")
            f.write(f"  检测框宽度: {width} 像素\n")
            f.write(f"  检测框高度: {height} 像素\n")
            f.write("-" * 40 + "\n\n")

            # 控制台输出
            print(f"检测框{i}:")
            print(f"  置信度: {conf:.3f}")
            print(f"  四个角点坐标:")
            print(f"    左上角: ({x1}, {y1})")
            print(f"    右上角: ({x2}, {y1})")
            print(f"    左下角: ({x1}, {y2})")
            print(f"    右下角: ({x2}, {y2})")
            print(f"  中心坐标: ({center_x}, {center_y})")
            print(f"  宽度: {width} 像素, 高度: {height} 像素")
            print("")

    print(f"\n所有坐标信息已保存到: {coord_file}")
    return coord_file


def main():
    print("======== 开始茎部检测作业 ========")

    # 获取当前检测的结果文件夹和当前计数
    current_results_dir, current_count = get_current_results_dir()
    print(f"当前检测次数: {current_count}")
    print(f"当前检测结果保存路径: {current_results_dir}")

    try:
        # 1. 移动到初始拍照位置
        print("\n1. 移动到初始拍照位置...")
        camera_position = [-0.1, -0.533, 0.6, 3.1415926, 0, 0]  # 初始位置
        move_to_tcp(camera_position)
        print("已移动到拍照位置")

        # 2. 拍照
        print("\n2. 图像采集...")
        save_path1 = os.path.join(current_results_dir, "original_capture.jpg")
        capture_image(save_path1)
        print(f"原始照片已保存: {save_path1}")

        # 3. 茎部检测并获取坐标
        print("\n3. 茎部检测...")
        model_path = 'D:/ultralytics-8.3.25/runs/detect/train12/weights/best.pt'  # 请确认路径正确
        stem_result_path, detection_data = detect_stem_and_get_coordinates(
            save_path1, model_path, current_results_dir
        )

        # 4. 保存坐标信息到文件
        print("\n4. 保存坐标信息...")
        save_coordinates_to_file(detection_data, current_results_dir)

        # 5. 完成当前检测，递增检测计数
        new_count = increment_detection_count()
        print(f"\n当前检测完成！")
        print(f"原始照片: {save_path1}")
        print(f"茎部检测结果: {stem_result_path}")
        print(f"所有结果保存在: {current_results_dir}")
        print(f"下一次检测将保存到: D_{new_count}")

    except Exception as e:
        print(f"\n!!! 发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 关闭机器人连接
        robot.close()
        print("\n======= 作业完成 =======")


if __name__ == "__main__":
    main()