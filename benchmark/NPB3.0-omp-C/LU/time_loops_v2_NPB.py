import sys
from clang.cindex import Index, CursorKind
from clang import cindex
cindex.Config.set_library_file("/usr/lib/llvm-16/lib/libclang.so")
import subprocess
import re
import json
import os

# ==============================================================================
# 步骤一：使用Clang AST查找最外层循环
# ==============================================================================
def find_outermost_loops_with_clang(c_file_path):
    index = Index.create()
    tu = index.parse(c_file_path, args=['-std=c11'])

    if not tu:
        print(f"错误: 无法解析文件 {c_file_path}")
        return []

    all_loops_extents = []
    for node in tu.cursor.walk_preorder():
        if node.kind == CursorKind.FOR_STMT:
            all_loops_extents.append((node.extent.start.line, node.extent.end.line))
            
    outermost_loops = []
    for current_loop in all_loops_extents:
        is_nested = any(
            current_loop[0] > other_loop[0] and current_loop[1] < other_loop[1]
            for other_loop in all_loops_extents if current_loop != other_loop
        )
        if not is_nested:
            outermost_loops.append(current_loop)
            
    outermost_loops.sort(key=lambda x: x[0])
    return [(start, end, f"auto_loop_{i}") for i, (start, end) in enumerate(outermost_loops, 1)]

# ==============================================================================
# 步骤二：插入计时代码，loops已按起始行升序排列
# ==============================================================================
def insert_timing_code(src_lines, loops):
    # 先插入头文件
    header_inserted = False
    if '#include <omp.h>' not in ''.join(src_lines):
        for i, line in enumerate(src_lines):
            if line.startswith('#include'):
                continue
            src_lines.insert(i, '#include <omp.h>\n')
            header_inserted = True
            break
    
    # 如果插入了头文件，所有循环行号都需要+1
    if header_inserted:
        loops = [(start + 1, end + 1, name) for start, end, name in loops]
    
    # 简单方法：在每个循环前直接声明变量并开始计时
    # 倒着插入，从最后一个循环开始，避免行号偏移问题
    for start, end, name in reversed(loops):
        # 在循环结束后插入结束计时
        if header_inserted:
            src_lines.insert(
                end,
                f'    double t_end_{name} = omp_get_wtime();\n'
                f'    printf("__LOOP_TIME__ {start-1} {end-1} {name} %.6f\\n", (t_end_{name} - t_start_{name}) * 1000);\n'
            )
            # 在循环开始前插入变量声明和开始计时
            src_lines.insert(start - 1, f'    double t_start_{name} = omp_get_wtime();\n')
        else:
            src_lines.insert(
                end,
                f'    double t_end_{name} = omp_get_wtime();\n'
                f'    printf("__LOOP_TIME__ {start} {end} {name} %.6f\\n", (t_end_{name} - t_start_{name}) * 1000);\n'
            )
            # 在循环开始前插入变量声明和开始计时
            src_lines.insert(start - 1, f'    double t_start_{name} = omp_get_wtime();\n')
    
    return src_lines

# ==============================================================================
# 主程序入口
# ==============================================================================
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("如何使用: python time_loops.py <输入C文件> <输出C文件>")
        sys.exit(1)

    input_c_file = sys.argv[1]
    output_c_file = sys.argv[2]

    print("正在使用 Clang AST 分析最外层循环...")
    loops = find_outermost_loops_with_clang(input_c_file)

    if not loops:
        print("在文件中没有找到符合条件的循环。")
        sys.exit(0)
    
    print(f"找到 {len(loops)} 个最外层循环: {loops}")
    
    # 读取原C文件
    with open(input_c_file, 'r') as f:
        src_lines = f.readlines()

    # 插入计时代码
    new_lines = insert_timing_code(src_lines, loops)

    # 写入新文件
    with open(output_c_file, 'w') as f:
        f.writelines(new_lines)

    print(f"已生成插桩文件: {output_c_file}")
    
    # 确保所有中间文件和输出都在tmp目录中
    output_dir = 'tmp'
    os.makedirs(output_dir, exist_ok=True)
    
    # 编译和链接
    obj_file = os.path.join(output_dir, os.path.basename(output_c_file).replace('.c', '.o'))
    exe_file = os.path.join(output_dir, os.path.basename(output_c_file).replace('.c', '.timed'))
    common_dir = '../common'
    current_dir = '.'  # 当前BT目录，包含header.h
    
    # 生成 jsonl 文件名，也放在tmp目录中
    jsonl_file = os.path.join(output_dir, os.path.splitext(os.path.basename(output_c_file))[0] + '_loop_times.jsonl')
    # 1. 编译
    # 替换编译命令，添加当前目录和common目录到include路径
    subprocess.run(['gcc', '-c', f'-I{common_dir}', f'-I{current_dir}', '-O3', '-fopenmp', output_c_file, '-o', obj_file], check=True)
    # 2. 链接
    subprocess.run([
        'gcc', '-fopenmp', '-lm', '-o', exe_file, obj_file,
        f'{common_dir}/c_print_results.o',
        f'{common_dir}/c_randdp.o',
        f'{common_dir}/c_timers.o',
        f'{common_dir}/c_wtime.o',
        '-lm'
    ], check=True)
    # 3. 运行
    result = subprocess.run([exe_file], capture_output=True, text=True)
    output = result.stdout

    # 4. 提取、去重、排序并写jsonlf
    pattern = re.compile(r'__LOOP_TIME__ (\d+) (\d+) (auto_loop_\d+) ([\d\.]+)')
    records = {}
    for line in output.splitlines():
        m = pattern.match(line)
        if m:
            start, end, name, ms = m.groups()
            records[name] = {
                "name": name,
                "start": int(start),
                "end": int(end),
                "time": f"{ms} ms"
            }

    # 按 auto_loop_X 的数字排序
    def loop_key(rec):
        return int(rec["name"].split('_')[-1])

    sorted_records = sorted(records.values(), key=loop_key)

    with open(jsonl_file, 'w') as f:
        for rec in sorted_records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    print(f"已输出 {jsonl_file}")