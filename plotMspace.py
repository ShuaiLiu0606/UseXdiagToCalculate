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
            
            # 解析坐标点（布里渊区图不需要）
            if line.startswith('Coordinates = ['):
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(']'):
                    i += 1
            
            # 跳过相互作用部分
            elif line.startswith('Interactions = ['):
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(']'):
                    i += 1
            
            # 解析FBZ
            elif line.startswith('FBZ = ['):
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
                                data['fbz'].append([x, y])
                            except ValueError:
                                pass
                    i += 1
            
            # 解析SBZ
            elif line.startswith('SBZ = ['):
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
                                data['sbz'].append([x, y])
                            except ValueError:
                                pass
                    i += 1
            
            # 解析动量点
            elif line.startswith('momentum = ['):
                content = line.split('[', 1)[1].split(']')[0]
                parts = [p.strip() for p in content.split(',')]
                if len(parts) >= 2:
                    try:
                        kx = float(parts[0])
                        ky = float(parts[1])
                        data['momentums'].append([kx, ky])
                    except ValueError:
                        pass
            
            i += 1
    
    # 调试输出
    print(f"解析结果:")
    print(f"- FBZ点: {len(data['fbz'])} 个")
    print(f"- SBZ点: {len(data['sbz'])} 个")
    print(f"- 动量点: {len(data['momentums'])} 个")
    
    return data

def plot_brillouin_zone(file_path):
    data = parse_custom_toml(file_path)
    
    plt.figure(figsize=(10, 8))
    
    # 绘制FBZ（第一布里渊区）
    if data['fbz']:
        fbz = np.array(data['fbz'])
        plt.plot(fbz[:, 0], fbz[:, 1], 'b-', lw=2, label='FBZ')
        plt.fill(fbz[:, 0], fbz[:, 1], 'blue', alpha=0.1)
    
    # 绘制SBZ（第二布里渊区）
    if data['sbz']:
        sbz = np.array(data['sbz'])
        plt.plot(sbz[:, 0], sbz[:, 1], 'r--', lw=2, label='SBZ')
        plt.fill(sbz[:, 0], sbz[:, 1], 'red', alpha=0.05)
    
    # 绘制动量点
    if data['momentums']:
        momentums = np.array(data['momentums'])
        plt.scatter(momentums[:, 0], momentums[:, 1], s=120, c='green', 
                   marker='*', edgecolors='black', zorder=5, label='Momentum Points')
        
        # 为动量点添加标签
        for i, (x, y) in enumerate(momentums):
            plt.text(x, y, f'K{i}', fontsize=10, ha='right', va='bottom', 
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
    
    plt.title('Brillouin Zones and Momentum Points', fontsize=14)
    plt.xlabel('k_x', fontsize=12)
    plt.ylabel('k_y', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('brillouin_zones.jpg', dpi=300)
    plt.show()

# 使用示例
if __name__ == "__main__":

    #file_path = "./output/KG-12-C3.toml"  # 替换为您的文件路径

    file_path = "./output/KG-24-C6.toml"

    #file_path = "kitaev.24.toml"
    
    print("Plotting Brillouin zones...")
    plot_brillouin_zone(file_path)
    print("Done! Image saved as brillouin_zones.jpg")