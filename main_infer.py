import torch
import random
import time
import threading


def occupy_multi_gpu_memory_with_computation(gpu_ids, target_gb_per_gpu, enable_computation=True):
    """
    占用多个指定显卡的目标显存（GB）并可选地进行计算

    参数:
        gpu_ids: 显卡编号列表（例如 [0, 1, 2]）
        target_gb_per_gpu: 每个显卡目标占用显存（GB）
        enable_computation: 是否启用随机计算以提高显存利用率
    """
    tensors_on_gpus = []
    computation_threads = []
    stop_flags = {}

    for gpu_id in gpu_ids:
        # 检查显卡是否存在
        if gpu_id >= torch.cuda.device_count():
            print(f"警告: 显卡 {gpu_id} 不存在，跳过。当前可用显卡数量: {torch.cuda.device_count()}")
            continue

        # 切换到目标显卡
        device = torch.device(f"cuda:{gpu_id}")
        print(f"使用显卡: {torch.cuda.get_device_name(device)}")

        # 计算目标字节数（1GB ≈ 1024^3 字节，预留少量空间避免溢出）
        target_bytes = int(target_gb_per_gpu * 1024**3 * 0.99)  # 乘以 0.99 防止显存分配超限
        dtype = torch.float32  # 32位浮点数，每个元素占 4 字节
        element_size = dtype.itemsize  # 每个元素的字节数
        num_elements = target_bytes // element_size  # 计算需要的元素数量

        try:
            # 分配大张量占用显存（存放在目标显卡上）
            print(f"开始在GPU {gpu_id} 上分配约 {target_gb_per_gpu}GB 显存...")
            large_tensor = torch.empty(num_elements, dtype=dtype, device=device)  # 减少一些分配量为计算留空间
            tensors_on_gpus.append((gpu_id, large_tensor))
            print(f"GPU {gpu_id} 显存分配完成")

            # 如果启用了计算功能，则启动计算线程
            if enable_computation:
                stop_flag = threading.Event()
                stop_flags[gpu_id] = stop_flag

                compute_thread = threading.Thread(target=random_computation_worker, args=(gpu_id, large_tensor, stop_flag), daemon=True)
                computation_threads.append(compute_thread)
                compute_thread.start()
                print(f"GPU {gpu_id} 计算线程已启动")

        except RuntimeError as e:
            print(f"GPU {gpu_id} 显存分配失败: {e}")

    if tensors_on_gpus:
        print(f"所有显存分配完成，实际占用以 nvidia-smi 显示为准")
        if enable_computation:
            print("正在进行随机计算以提高显存利用率...")

        try:
            # 阻塞程序防止显存释放（按 Ctrl+C 终止程序释放显存）
            input("按 Ctrl+C 终止程序并释放显存...\n")
        except KeyboardInterrupt:
            pass
        finally:
            # 停止所有计算线程
            if enable_computation:
                for gpu_id, stop_flag in stop_flags.items():
                    stop_flag.set()

                # 等待所有线程结束
                for thread in computation_threads:
                    thread.join(timeout=2)

            # 显式释放显存
            del tensors_on_gpus
            torch.cuda.empty_cache()
    else:
        print("没有成功分配任何显存")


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


if __name__ == "__main__":
    # 示例：同时占用 GPU 4, 5，每张卡分配 70GB，并启用计算功能
    occupy_multi_gpu_memory_with_computation(gpu_ids=[4, 5], target_gb_per_gpu=70, enable_computation=True)
# import torch

# def occupy_multi_gpu_memory(gpu_ids, target_gb_per_gpu):
#     """
#     占用多个指定显卡的目标显存（GB）

#     参数:
#         gpu_ids: 显卡编号列表（例如 [0, 1, 2]）
#         target_gb_per_gpu: 每个显卡目标占用显存（GB）
#     """
#     tensors_on_gpus = []

#     for gpu_id in gpu_ids:
#         # 检查显卡是否存在
#         if gpu_id >= torch.cuda.device_count():
#             print(f"警告: 显卡 {gpu_id} 不存在，跳过。当前可用显卡数量: {torch.cuda.device_count()}")
#             continue

#         # 切换到目标显卡
#         device = torch.device(f"cuda:{gpu_id}")
#         print(f"使用显卡: {torch.cuda.get_device_name(device)}")

#         # 计算目标字节数（1GB ≈ 1024^3 字节，预留少量空间避免溢出）
#         target_bytes = int(target_gb_per_gpu * 1024**3 * 0.99)  # 乘以 0.99 防止显存分配超限
#         dtype = torch.float32  # 32位浮点数，每个元素占 4 字节
#         element_size = dtype.itemsize  # 每个元素的字节数
#         num_elements = target_bytes // element_size  # 计算需要的元素数量

#         try:
#             # 分配大张量占用显存（存放在目标显卡上）
#             print(f"开始在GPU {gpu_id} 上分配约 {target_gb_per_gpu}GB 显存...")
#             large_tensor = torch.empty(num_elements, dtype=dtype, device=device)
#             tensors_on_gpus.append(large_tensor)
#             print(f"GPU {gpu_id} 显存分配完成")

#         except RuntimeError as e:
#             print(f"GPU {gpu_id} 显存分配失败: {e}")

#     if tensors_on_gpus:
#         print(f"所有显存分配完成，实际占用以 nvidia-smi 显示为准")
#         try:
#             # 阻塞程序防止显存释放（按 Ctrl+C 终止程序释放显存）
#             input("按 Ctrl+C 终止程序并释放显存...\n")
#         except KeyboardInterrupt:
#             pass
#         finally:
#             # 显式释放显存
#             del tensors_on_gpus
#             torch.cuda.empty_cache()
#     else:
#         print("没有成功分配任何显存")

# if __name__ == "__main__":
#     # 示例：同时占用 GPU 0, 1, 2, 3，每张卡分配 50GB
#     occupy_multi_gpu_memory(gpu_ids=[4,5], target_gb_per_gpu=70)
