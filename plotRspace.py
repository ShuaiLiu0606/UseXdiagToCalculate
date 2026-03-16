import matplotlib.pyplot as plt
import numpy as np

def parse_custom_toml(file_path):
    data = {
        'coordinates': [],
        'fbz': [],
        'sbz': [],
        'momentums': []
    }
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # 解析坐标点
            if line.startswith('Coordinates = ['):
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(']'):
                    line = lines[i].strip()
                    if line.startswith('['):
                        content = line.split('[', 1)[1].split(']')[0]
                        parts = [p.strip() for p in content.split(',')]
                        if len(parts) >= 2:
                            try:
                                x = float(parts[0])
                                y = float(parts[1])
                                data['coordinates'].append([x, y])
                            except ValueError:
                                pass
                    i += 1
            
            # 跳过相互作用部分
            elif line.startswith('Interactions = ['):
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(']'):
                    i += 1
            
            # 跳过FBZ/SBZ部分（晶格图不需要）
            elif line.startswith('FBZ = ['):
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(']'):
                    i += 1
            elif line.startswith('SBZ = ['):
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(']'):
                    i += 1
            
            i += 1
    
    # 调试输出
    print(f"解析结果:")
    print(f"- 坐标点: {len(data['coordinates'])} 个")
    
    return data

def plot_lattice(file_path):
    data = parse_custom_toml(file_path)
    
    if not data['coordinates']:
        print("错误：未解析到任何坐标点！")
        return
    
    coords = np.array(data['coordinates'])
    
    plt.figure(figsize=(10, 8))
    
    # 绘制所有点
    plt.scatter(coords[:, 0], coords[:, 1], s=150, c='blue', edgecolors='black', zorder=5)
    
    # 为每个点添加标签
    for i, (x, y) in enumerate(coords):
        plt.text(x, y, str(i), fontsize=12, ha='center', va='center', 
                color='white', weight='bold', zorder=6)
    
    plt.title('Lattice Structure', fontsize=14)
    plt.xlabel('X Coordinate', fontsize=12)
    plt.ylabel('Y Coordinate', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('lattice_structure.jpg', dpi=300)
    plt.show()

# 使用示例
if __name__ == "__main__":

    file_path = "./output/KG-2-2-2sites.toml"  # 替换为您的文件路径

    #file_path = "./output/KG-12-C3.toml"  # 替换为您的文件路径

    #file_path = "kitaev.24.toml"
    
    print("Plotting lattice structure...")
    plot_lattice(file_path)
    print("Done! Image saved as lattice_structure.jpg")