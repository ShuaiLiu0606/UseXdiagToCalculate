import os
import time
import shutil
import subprocess
import numpy as np

# ---------------- 配置参数 ----------------
source_dir = os.path.dirname(os.path.abspath(__file__))
build_dir = os.path.join(source_dir, "build")
results_dir = os.path.join(source_dir, "KG_h0.000")
new_output_dir_pattern = "KG_theta{param1:.3f}PI_h{param2:.3f}"
#param1_values = np.append(np.arange(0.00, 0.06, 0.01), 1.00)

param1_values = [0.00]
param2_values = [0.00]
# 生成完整数组
#full_array = np.append(np.arange(0.36, 0.68, 0.02), 0.68)

# 跳过能被0.05整除的数字
#param2_values = np.array([x for x in full_array if abs(round(x/0.05) * 0.05 - x) > 1e-10])

# ---------------- 工具函数 ----------------
def build_once():
    """只编译一次可执行文件"""
    if not os.path.exists(build_dir):
        os.makedirs(build_dir)

    print("配置 CMake...")
    subprocess.run(["cmake", "-S", ".", "-B", "build"], cwd=source_dir, check=True)

    print("构建项目...")
    subprocess.run(["cmake", "--build", "build"], cwd=source_dir, check=True)
    print("构建成功！")

def run_program(param1, param2, output_path):
    """在指定目录下运行 build/my_pro 并保存日志，同时返回运行时间"""
    executable_path = os.path.join(build_dir, "my_pro")
    if not os.path.exists(executable_path):
        raise FileNotFoundError(f"找不到可执行文件 {executable_path}")

    print(f"Running ./my_pro theta={param1:.3f}, h={param2:.3f} ...")
    log_file = os.path.join(output_path, f"log_theta{param1:.3f}_h{param2:.3f}.dat")

    start_time = time.perf_counter()
    with open(log_file, "w") as f:
        subprocess.run(
            [executable_path, str(param1), str(param2)],
            cwd=output_path,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True
        )
    end_time = time.perf_counter()
    elapsed = end_time - start_time
    return elapsed

# ---------------- 主程序 ----------------
success_count = 0
total_count = len(param1_values) * len(param2_values)

# 编译一次
build_once()

# 确保 results 目录存在
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

para_file = os.path.join(results_dir, "Para.dat")
with open(para_file, "w") as f:
    f.write("# theta     h\n")
    for i, param1 in enumerate(param1_values):
        for j, param2 in enumerate(param2_values):
            f.write(f"{param1:.6f}  {param2:.6f}\n")

for i, param1 in enumerate(param1_values):
    for j, param2 in enumerate(param2_values):

        print(f"\n=== 处理参数: theta={param1:.3f}, Field={param2:.3f} "
              f"({i*len(param2_values)+j+1}/{total_count}) ===")
        try:
            # 为每个参数组合创建独立的输出目录
            output_name = new_output_dir_pattern.format(param1=param1, param2=param2)
            current_output_dir = os.path.join(results_dir, output_name)
            
            # 清空或创建目录
            if os.path.exists(current_output_dir):
                shutil.rmtree(current_output_dir)
            os.makedirs(current_output_dir)
            
            # 运行程序并记录耗时
            elapsed = run_program(param1, param2, current_output_dir)
            print(f"✅ 运行完成: theta={param1:.3f}, h={param2:.3f}, "
                  f"耗时 {elapsed:.2f} 秒")
            success_count += 1
            
        except subprocess.CalledProcessError:
            print(f"❌ 运行失败：theta={param1:.3f}, h={param2:.3f}")
        except Exception as e:
            print(f"⚠️ 未知错误: {e}")

print(f"\n=== 全部完成 ===")
print(f"成功处理: {success_count}/{total_count}")
print(f"所有结果已保存在 '{results_dir}' 目录.")
