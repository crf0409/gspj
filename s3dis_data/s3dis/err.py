
import numpy as np
import os
import shutil

def add_default_color(input_file, output_file, default_color=(255, 0, 0)):
    """
    为点云文件添加默认颜色
    """
    try:
        # 读取点云数据
        data = np.loadtxt(input_file)
        
        print(f"处理文件: {input_file}")
        print(f"原始数据形状: {data.shape}")
        
        # 移除原来的两个颜色值，保留点坐标
        points = data[:, :-2]  # 保留除最后两列外的所有数据
        
        print(f"点坐标数据形状: {points.shape}")
        
        # 创建新的颜色数组
        colors = np.tile(default_color, (len(points), 1))
        
        # 合并点坐标和新的颜色
        converted_data = np.column_stack([points, colors])
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        # 保存转换后的数据
        np.savetxt(output_file, converted_data, fmt='%.6f')
        
        print(f"✓ 成功转换")
        print(f"  输出数据形状: {converted_data.shape}")
        print(f"  保存为: {output_file}\n")
        
        return True
        
    except Exception as e:
        print(f"✗ 处理失败 - 错误: {str(e)}\n")
        return False

def batch_process_with_structure(root_folder, output_root="converted_points", default_color=(255, 0, 0)):
    """
    批量处理文件夹及其所有子文件夹，保持原有目录结构
    
    参数:
    - root_folder: 根文件夹路径
    - output_root: 输出根文件夹名称
    - default_color: 默认RGB颜色
    """
    # 创建输出根文件夹
    output_base_dir = os.path.join(root_folder, output_root)
    
    print("开始批量处理点云文件（包含子文件夹）...")
    print("=" * 60)
    
    # 统计处理结果
    processed_count = 0
    failed_count = 0
    
    # 遍历根文件夹及其所有子文件夹
    for root, dirs, files in os.walk(root_folder):
        for filename in files:
            if filename.endswith('.txt'):
                # 输入文件完整路径
                input_path = os.path.join(root, filename)
                
                # 计算相对路径，用于保持目录结构
                relative_path = os.path.relpath(root, root_folder)
                
                # 输出文件路径（保持原有目录结构）
                if relative_path == '.':
                    # 如果在根文件夹
                    output_dir = output_base_dir
                else:
                    output_dir = os.path.join(output_base_dir, relative_path)
                
                output_path = os.path.join(output_dir, filename)
                
                # 跳过输出文件夹本身（避免递归处理）
                if root.startswith(output_base_dir):
                    continue
                
                print(f"处理: {os.path.join(relative_path, filename)}")
                
                # 处理文件
                if add_default_color(input_path, output_path, default_color):
                    processed_count += 1
                else:
                    failed_count += 1
    
    print("=" * 60)
    print(f"批量处理完成！")
    print(f"成功处理: {processed_count} 个文件")
    print(f"处理失败: {failed_count} 个文件")
    print(f"输出根文件夹: {output_base_dir}")

# 使用示例
if __name__ == "__main__":
    # 设置你的根文件夹路径
    root_folder = r"Stanford3dDataset_v1.2_Aligned_Version"  # 请替换为你的实际路径
    
    default_color = (255, 0, 0)  # 红色
    
    # 执行批量处理
    batch_process_with_structure(root_folder, "converted_points", default_color)