import torch

def occupy_gpu_memory(gpu_id=0, target_gb=70):
    """
    占用指定显卡的目标显存（GB）
    
    参数:
        gpu_id: 显卡编号（默认 0）
        target_gb: 目标占用显存（GB，默认 70）
    """
    # 检查显卡是否存在
    if gpu_id >= torch.cuda.device_count():
        raise ValueError(f"显卡 {gpu_id} 不存在，当前可用显卡数量: {torch.cuda.device_count()}")
    
    # 切换到目标显卡
    device = torch.device(f"cuda:{gpu_id}")
    print(f"使用显卡: {torch.cuda.get_device_name(device)}")
    
    # 计算目标字节数（1GB ≈ 1024^3 字节，预留少量空间避免溢出）
    target_bytes = int(target_gb * 1024**3 * 0.99)  # 乘以 0.99 防止显存分配超限
    dtype = torch.float32  # 32位浮点数，每个元素占 4 字节
    element_size = dtype.itemsize  # 每个元素的字节数
    num_elements = target_bytes // element_size  # 计算需要的元素数量
    
    try:
        # 分配大张量占用显存（存放在目标显卡上）
        print(f"开始分配约 {target_gb}GB 显存...")
        large_tensor = torch.empty(num_elements, dtype=dtype, device=device)
        print(f"显存分配完成，实际占用以 nvidia-smi 显示为准")
        
        # 阻塞程序防止显存释放（按 Ctrl+C 终止程序释放显存）
        input("按 Ctrl+C 终止程序并释放显存...\n")
        
    except RuntimeError as e:
        print(f"显存分配失败: {e}")
    finally:
        # 显式释放显存（程序退出时自动释放，此处为冗余处理）
        if 'large_tensor' in locals():
            del large_tensor
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # 可修改参数：指定显卡编号（如 gpu_id=1）和目标显存（如 target_gb=70）
    occupy_gpu_memory(gpu_id=3, target_gb=70)
