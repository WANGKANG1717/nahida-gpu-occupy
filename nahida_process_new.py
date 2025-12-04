import time
import subprocess
import datetime
import sys

# ================= 配置区域 =================
# 监控的 GPU 编号 (通常是 0, 1, 2...)
GPU_ID = 3

# 显存阈值 (MB)。如果显存使用量低于这个值，视为“空闲”
# 建议设置得比系统基础占用稍高一点，例如 1000MB 或 2000MB
MEMORY_THRESHOLD_MB = 1000

# 持续空闲时间 (秒)。
# 只有连续空闲超过这个时间，才会启动占用程序
# 例如：300 表示持续空闲 5 分钟才启动
IDLE_DURATION_SECONDS = 10

# 占用显存的大小 (MB)。启动 Nahida 后占用多少显存
# 设置为 -1 则尝试占用剩余所有显存
OCCUPY_SIZE_MB = 70000
# ===========================================


def get_gpu_memory_used(gpu_id):
    """
    使用 nvidia-smi 获取指定 GPU 的显存使用量 (MB)
    """
    try:
        result = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,nounits,noheader', f'--id={gpu_id}'], encoding='utf-8')
        return int(result.strip())
    except Exception as e:
        print(f"获取显存信息失败: {e}")
        return 999999  # 返回一个大数值防止误触发


def start_nahida():
    """
    纳西妲(Nahida) 启动！
    这里是实际占用显存的逻辑
    """
    try:
        import torch

        print(f"\n[{datetime.datetime.now()}] 🌱 Nahida 正在启动...")

        # 检查 CUDA 是否可用
        if not torch.cuda.is_available():
            print("错误: 也就是没有检测到 GPU，无法占用。")
            return

        device = torch.device(f"cuda:{GPU_ID}")

        # 计算要占用的显存大小
        # float32 占用 4 bytes。 1 MB = 1024 * 1024 bytes
        # 元素数量 = (MB * 1024 * 1024) / 4

        target_mb = OCCUPY_SIZE_MB
        if target_mb == -1:
            # 如果设置为 -1，则获取当前剩余显存并占用 90%
            total = torch.cuda.get_device_properties(device).total_memory / (1024**2)
            used = get_gpu_memory_used(GPU_ID)
            target_mb = int((total - used) * 0.9)

        print(f"[{datetime.datetime.now()}] 正在申请 {target_mb} MB 显存...")

        # 创建一个巨大的张量
        num_elements = int(target_mb * 1024 * 1024 / 4)
        x = torch.zeros(num_elements, dtype=torch.float32, device=device)

        print(f"[{datetime.datetime.now()}] 🟢 显卡已成功被 Nahida 捕获！(显存占用中...)")
        print("程序进入休眠保持状态，按 Ctrl+C 停止...")

        # 死循环保持占用，每分钟打印一次心跳
        while True:
            # 做一点点微小的运算防止被某些极端的杀进程脚本识别为僵尸进程
            y = x[0] * 1.0
            time.sleep(60)

    except ImportError:
        print("错误: 需要安装 pytorch 才能占用显存。请运行 pip install torch")
    except Exception as e:
        print(f"Nahida 启动失败: {e}")


def main():
    print(f"🛡️  显卡守卫模式已开启 | 目标 GPU: {GPU_ID}")
    print(f"📉 触发条件: 显存 < {MEMORY_THRESHOLD_MB}MB 持续 {IDLE_DURATION_SECONDS} 秒")

    low_usage_start_time = None

    try:
        while True:
            current_used = get_gpu_memory_used(GPU_ID)
            now = time.time()

            if int(now) % IDLE_DURATION_SECONDS == 0:
                print(f"当前{GPU_ID}卡占用：{current_used}MB")

            if current_used < MEMORY_THRESHOLD_MB:
                # 显存低于阈值
                if low_usage_start_time is None:
                    # 刚开始变低，记录时间
                    low_usage_start_time = now
                    print(f"[{datetime.datetime.now()}] ⚠️  显存低 ({current_used}MB)，开始倒计时...")
                else:
                    # 已经低了一段时间了，计算持续时间
                    elapsed = int(now - low_usage_start_time)
                    remaining = IDLE_DURATION_SECONDS - elapsed

                    # 可以在这里打印倒计时，为了不刷屏，每 10 秒打印一次
                    if elapsed % 10 == 0:
                        print(f"\r⏳ 持续空闲: {elapsed}s / {IDLE_DURATION_SECONDS}s (当前: {current_used}MB)", end="")

                    if elapsed >= IDLE_DURATION_SECONDS:
                        print(f"\n[{datetime.datetime.now()}] 🚀 达到触发时间！启动占用程序！")
                        start_nahida()
                        # start_nahida 里面是死循环，所以一旦启动，监控循环就结束了
                        break
            else:
                # 显存高于阈值（有人在用）
                if low_usage_start_time is not None:
                    print(f"\n[{datetime.datetime.now()}] ✅ 检测到显存上升 ({current_used}MB)，重置倒计时。")
                    low_usage_start_time = None
                else:
                    # 正常工作状态，每30秒打印一次状态表明自己在运行
                    # print(f"[{datetime.datetime.now()}] 监控中... 当前占用: {current_used}MB")
                    pass

            time.sleep(1)  # 每2秒检查一次

    except KeyboardInterrupt:
        print("\n🛑 监控已停止。")


if __name__ == "__main__":
    main()
