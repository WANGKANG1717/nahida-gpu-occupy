import time
import subprocess
import datetime
import sys
import torch
import random
import threading
import argparse


def get_parser():
    """
    创建命令行参数解析器
    """
    parser = argparse.ArgumentParser(description="显卡监控与显存占用工具")

    # GPU相关参数
    parser.add_argument('--gpu_ids', type=int, nargs='+', default=[5], help='监控的GPU编号列表 (默认: [5])')
    parser.add_argument('--memory', type=int, default=3000, help='显存阈值(MB)，低于此值视为"空闲" (默认: 3000)')
    parser.add_argument('--idle_duration', type=int, default=10, help='持续空闲时间(秒)，超过此时间启动占用程序 (默认: 10)')
    parser.add_argument('--occupy_size', type=int, default=50000, help='占用显存大小(MB) (默认: 50000)')
    parser.add_argument('--enable_computation', action='store_true', default=True, help='是否启用计算以提高显存利用率 (默认: 开启)')
    parser.add_argument('--disable_computation', dest='enable_computation', action='store_false', help='禁用计算功能')

    return parser


parser = get_parser()
args = parser.parse_args()

# ================= 配置区域 =================
# 监控的 GPU 编号列表
GPU_IDS = args.gpu_ids  # 根据您的日志，将默认值改为 [4, 5]

# 显存阈值 (MB)。如果显存使用量低于这个值，视为"空闲"
# 建议设置得比系统基础占用稍高一点，例如 1000MB 或 2000MB
MEMORY_THRESHOLD_MB = args.memory
# 持续空闲时间 (秒)。
# 只有连续空闲超过这个时间，才会启动占用程序
IDLE_DURATION_SECONDS = args.idle_duration

# 占用显存的大小 (MB)。启动 Nahida 后占用多少显存
# 设置为 -1 则尝试占用剩余所有显存
OCCUPY_SIZE_MB = args.occupy_size
# 是否启用计算以提高显存利用率
ENABLE_COMPUTATION = args.enable_computation
# ===========================================

# 存储每个GPU的状态信息
gpu_states = {}
# 存储占用的张量和计算线程
occupied_tensors = {}
computation_threads = {}
stop_flags = {}


def get_gpu_memory_used(gpu_id):
    """
    使用 nvidia-smi 获取指定 GPU 的显存使用量 (MB)
    """
    try:
        # 兼容 Unix/Linux 环境
        result = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,nounits,noheader', f'--id={gpu_id}'], encoding='utf-8', stderr=subprocess.PIPE)
        return int(result.strip())
    except subprocess.CalledProcessError as e:
        print(f"获取 GPU {gpu_id} 显存信息失败 (nvidia-smi 错误): {e}")
        return 999999
    except FileNotFoundError:
        print(f"获取 GPU {gpu_id} 显存信息失败: 找不到 nvidia-smi 命令。")
        return 999999
    except Exception as e:
        print(f"获取 GPU {gpu_id} 显存信息失败: {e}")
        return 999999  # 返回一个大数值防止误触发


def occupy_multi_gpu_memory_with_computation(gpu_ids, target_gb_per_gpu, enable_computation=True):
    """
    占用多个指定显卡的目标显存（GB）并可选地进行计算
    """
    global occupied_tensors, computation_threads, stop_flags

    tensors_on_gpus = []
    threads = []

    # 临时字典用于本次操作的 flags 和 threads，结束后合并到全局
    temp_occupied_tensors = {}
    temp_computation_threads = {}
    temp_stop_flags = {}

    for gpu_id in gpu_ids:
        if gpu_id >= torch.cuda.device_count():
            print(f"警告: 显卡 {gpu_id} 不存在，跳过。当前可用显卡数量: {torch.cuda.device_count()}")
            continue

        device = torch.device(f"cuda:{gpu_id}")

        # 确保清理旧资源，防止重复分配
        release_gpu_resources([gpu_id])

        # 计算目标字节数
        target_bytes = int(target_gb_per_gpu * 1024**3 * 0.99)
        dtype = torch.float32
        element_size = dtype.itemsize
        num_elements = target_bytes // element_size

        try:
            print(f"开始在GPU {gpu_id} 上分配约 {target_gb_per_gpu:.2f}GB 显存...")
            # 分配大张量占用显存
            large_tensor = torch.empty(num_elements, dtype=dtype, device=device)
            temp_occupied_tensors[gpu_id] = large_tensor
            print(f"GPU {gpu_id} 显存分配完成")

            # 如果启用了计算功能，则启动计算线程
            if enable_computation:
                stop_flag = threading.Event()
                temp_stop_flags[gpu_id] = stop_flag

                compute_thread = threading.Thread(target=random_computation_worker, args=(gpu_id, large_tensor, stop_flag), daemon=True)
                temp_computation_threads[gpu_id] = compute_thread
                compute_thread.start()
                print(f"GPU {gpu_id} 计算线程已启动")

        except RuntimeError as e:
            print(f"GPU {gpu_id} 显存分配失败: {e}")

    # 将临时资源合并到全局字典
    occupied_tensors.update(temp_occupied_tensors)
    computation_threads.update(temp_computation_threads)
    stop_flags.update(temp_stop_flags)

    if temp_occupied_tensors:
        print(f"所有显存分配完成，实际占用以 nvidia-smi 显示为准")
        return True
    else:
        print("没有成功分配任何显存")
        return False


def random_computation_worker(gpu_id, tensor, stop_flag):
    """
    在指定GPU上对张量进行随机计算的工作线程

    参数:
        gpu_id: GPU编号
        tensor: 要进行计算的张量
        stop_flag: 停止标志
    """
    device = torch.device(f"cuda:{gpu_id}")

    while not stop_flag.is_set():
        try:
            # 执行随机计算操作以提高显存利用率
            with torch.no_grad():
                # 随机选择一种计算操作
                operation = random.randint(0, 3)

                if operation == 0:
                    # 矩阵乘法运算
                    size = min(1024, tensor.shape[0] // 100)  # 动态调整大小避免OOM
                    if size > 10:
                        a = torch.randn(size, size, device=device)
                        b = torch.randn(size, size, device=device)
                        result = torch.mm(a, b)
                        del a, b, result

                elif operation == 1:
                    # 张量统计运算
                    _ = torch.mean(tensor)
                    _ = torch.std(tensor)

                elif operation == 2:
                    # 张量变换运算
                    chunk_size = min(1000000, tensor.shape[0] // 10)
                    if chunk_size > 1000:
                        indices = torch.randperm(chunk_size, device=device)[: chunk_size // 10]
                        subset = tensor[indices]
                        transformed = torch.sin(subset) + torch.cos(subset)
                        del subset, transformed

                else:
                    # 简单的张量运算
                    temp = tensor[: min(1000000, tensor.shape[0])] * random.uniform(0.5, 2.0)
                    temp = torch.relu(temp)
                    del temp

            # 短暂休眠以控制计算频率
            time.sleep(0.1)

        except Exception as e:
            print(f"GPU {gpu_id} 计算过程中出现错误: {e}")
            time.sleep(1)


def release_gpu_resources(gpu_ids):
    """
    释放指定GPU上的资源
    """
    global occupied_tensors, computation_threads, stop_flags

    # 停止计算线程
    for gpu_id in gpu_ids:
        if gpu_id in stop_flags:
            stop_flags[gpu_id].set()

    # 等待线程结束
    for gpu_id in gpu_ids:
        if gpu_id in computation_threads:
            # 设置一个等待超时时间
            computation_threads[gpu_id].join(timeout=2)
            if computation_threads[gpu_id].is_alive():
                print(f"警告: GPU {gpu_id} 计算线程未能及时停止。")

    # 删除张量，显式清除引用
    for gpu_id in gpu_ids:
        if gpu_id in occupied_tensors:
            del occupied_tensors[gpu_id]

    # 清理记录
    for gpu_id in gpu_ids:
        if gpu_id in stop_flags:
            del stop_flags[gpu_id]
        if gpu_id in computation_threads:
            del computation_threads[gpu_id]
        if gpu_id in occupied_tensors:
            pass  # 已经删除了，不需要再次操作

    # 清理CUDA缓存
    torch.cuda.empty_cache()
    print(f"GPU {gpu_ids} 资源释放完成并清除了 CUDA 缓存。")


def start_nahida(gpu_id):
    """
    纳西妲(Nahida) 启动！
    """
    try:
        print(f"\n[{datetime.datetime.now()}] 🌱 Nahida 正在启动 GPU {gpu_id}...")

        if not torch.cuda.is_available():
            print("错误: 没有检测到 GPU，无法占用。")
            return False

        # 计算要占用的显存大小 (MB)
        target_mb = OCCUPY_SIZE_MB
        if target_mb == -1:
            # 如果设置为 -1，则获取当前剩余显存并占用 90%
            device = torch.device(f"cuda:{gpu_id}")
            total = torch.cuda.get_device_properties(device).total_memory / (1024**2)
            used = get_gpu_memory_used(gpu_id)
            target_mb = int((total - used) * 0.9)

        target_gb = target_mb / 1024.0
        print(f"[{datetime.datetime.now()}] 正在申请 {target_mb} MB ({target_gb:.2f} GB) 显存...")

        # 占用显存并启动计算
        success = occupy_multi_gpu_memory_with_computation([gpu_id], target_gb, ENABLE_COMPUTATION)
        return success

    except ImportError:
        print("错误: 需要安装 pytorch 才能占用显存。请运行 pip install torch")
        return False
    except Exception as e:
        print(f"Nahida 启动失败: {e}")
        return False


def main():
    global gpu_states

    # 检查 PyTorch 是否可用
    try:
        if not torch.cuda.is_available() and any(id < 0 for id in GPU_IDS):
            print("警告: CUDA 不可用，但您配置了 GPU_IDS。本脚本可能无法正常工作。")
    except NameError:
        print("错误: 需要安装 pytorch 才能运行此脚本。")
        sys.exit(1)

    print(f"🛡️  多显卡守卫模式已开启 | 目标 GPUs: {GPU_IDS}")
    print(f"📉 触发条件: 显存 < {MEMORY_THRESHOLD_MB}MB 持续 {IDLE_DURATION_SECONDS} 秒")

    # 初始化GPU状态
    for gpu_id in GPU_IDS:
        gpu_states[gpu_id] = {'low_usage_start_time': None, 'is_occupied': False, 'last_print_time': 0}  # 用于控制状态打印频率

    try:
        while True:
            current_time = time.time()

            # 检查每个GPU的状态
            for gpu_id in GPU_IDS:
                current_used = get_gpu_memory_used(gpu_id)
                state = gpu_states[gpu_id]

                # --- 状态打印 (每 10 秒) ---
                if current_time - state.get('last_print_time', 0) >= 10:
                    status = "已占用" if state['is_occupied'] else f"{current_used}MB"
                    if state['low_usage_start_time']:
                        elapsed = int(current_time - state['low_usage_start_time'])
                        status += f" (计时: {elapsed}s)"
                    print(f"[{datetime.datetime.now()}] GPU {gpu_id}: 状态: {status}")
                    state['last_print_time'] = current_time

                # --- BUG 修复核心逻辑 ---
                if state['is_occupied']:
                    # 1. 显卡已被自身占用。此时高显存是预期行为，不应触发释放。
                    # 2. 只有当显存使用量低于阈值时，才认为外部任务可能“挤占”了 Nahida 并导致其资源释放，从而需要重置状态。
                    if current_used < MEMORY_THRESHOLD_MB:
                        print(f"\n[{datetime.datetime.now()}] ⚠️ 检测到 GPU {gpu_id} 显存异常下降 ({current_used}MB)，可能已被外部释放/挤占，释放残余资源...")
                        # 确保清理残余
                        release_gpu_resources([gpu_id])
                        state['is_occupied'] = False
                        state['low_usage_start_time'] = current_time  # 立即重新开始计时

                    # 无论如何，已占用状态下的显卡都跳过下面的空闲/高负载判断。
                    continue
                # --- BUG 修复核心逻辑 END ---

                # --- 正常监控逻辑 (仅在 is_occupied == False 时执行) ---

                if current_used < MEMORY_THRESHOLD_MB:
                    # 显存低于阈值 (空闲状态开始)
                    if state['low_usage_start_time'] is None:
                        # 刚开始变低，记录时间
                        state['low_usage_start_time'] = current_time
                        print(f"[{datetime.datetime.now()}] ⚠️ GPU {gpu_id} 显存低 ({current_used}MB)，开始倒计时...")
                    else:
                        # 已经低了一段时间了，计算持续时间
                        elapsed = int(current_time - state['low_usage_start_time'])

                        # 持续倒计时和触发占用
                        if elapsed % 10 == 0 and IDLE_DURATION_SECONDS > 10:
                            remaining = IDLE_DURATION_SECONDS - elapsed
                            print(f"\r⏳ GPU {gpu_id} 持续空闲: {elapsed}s / {IDLE_DURATION_SECONDS}s (当前: {current_used}MB)", end="", flush=True)

                        if elapsed >= IDLE_DURATION_SECONDS:
                            print(f"\n[{datetime.datetime.now()}] 🚀 GPU {gpu_id} 达到触发时间！启动占用程序！")
                            success = start_nahida(gpu_id)

                            # 启动后，立即更新状态
                            state['low_usage_start_time'] = None
                            if success:
                                state['is_occupied'] = True
                                print(f"[{datetime.datetime.now()}] 🟢 GPU {gpu_id} 显卡已成功被 Nahida 捕获！")
                            else:
                                print(f"[{datetime.datetime.now()}] 🔴 GPU {gpu_id} Nahida 启动失败！")
                else:
                    # 显存高于阈值 (有人在用或系统高占用)
                    if state['low_usage_start_time'] is not None:
                        # 检测到 GPU 显存上升，重置倒计时
                        print(f"\n[{datetime.datetime.now()}] ✅ 检测到 GPU {gpu_id} 显存上升 ({current_used}MB)，重置倒计时。")
                        state['low_usage_start_time'] = None

            time.sleep(1)  # 每秒检查一次

    except KeyboardInterrupt:
        print("\n🛑 监控已停止，正在释放资源...")
        # 释放所有占用的资源
        occupied_gpus = [gpu_id for gpu_id, state in gpu_states.items() if state['is_occupied']]
        if occupied_gpus:
            release_gpu_resources(occupied_gpus)
        print("✅ 资源已释放，程序退出。")


if __name__ == "__main__":
    main()
