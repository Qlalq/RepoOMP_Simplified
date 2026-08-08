import sys
import re
from collections import defaultdict

def analyze_llvm_ir(llvm_ir_code):
    """分析LLVM IR代码，提取函数调用和全局变量访问信息"""
    all_functions = []
    func_calls = defaultdict(set)
    func_reads = defaultdict(set)
    func_writes = defaultdict(set)
    
    current_func = None
    
    for line in llvm_ir_code.split('\n'):
        line = line.strip()
        
        # 函数定义
        func_match = re.match(r'define .*? (@\w+)\(', line)
        if func_match:
            current_func = func_match.group(1)
            all_functions.append(current_func)
            continue
        
        if not current_func:
            continue
        
        # 函数调用
        call_match = re.search(r'call .*? (@\w+)\(', line)
        if call_match:
            called_func = call_match.group(1)
            func_calls[current_func].add(called_func)
            
        # 读操作
        read_match = re.search(r'load [^,]+,\s*.*?(@\w+)', line)
        if read_match:
            global_var = read_match.group(1)
            func_reads[current_func].add(global_var)

        # 写操作
        write_match = re.search(r'store [^,]+,\s*.*?(@\w+)', line)
        if write_match:
            global_var = write_match.group(1)
            func_writes[current_func].add(global_var)
            
    # 过滤只保留定义的函数
    defined_funcs = set(all_functions)
    for func in func_calls:
        func_calls[func] = func_calls[func].intersection(defined_funcs)

    return sorted(all_functions), func_calls, func_reads, func_writes

def build_dependency_matrix(all_functions, func_calls, func_reads, func_writes):
    """构建函数依赖关系矩阵，只计算直接依赖和调用依赖，不进行传递闭包"""
    n = len(all_functions)
    func_to_index = {name: i for i, name in enumerate(all_functions)}
    matrix = [[False for _ in range(n)] for _ in range(n)]
    
    # 1. 所有函数都有自依赖，除非该函数只读公共变量
    for i, func in enumerate(all_functions):
        # 如果函数有写全局变量操作或调用其他函数（这些函数有写全局变量操作），则认为有自依赖
        has_write_dependency = bool(func_writes.get(func, set()))  # 检查是否有写操作
        calls_with_writes = any(func_writes.get(called_func, set()) for called_func in func_calls.get(func, set()))  # 检查调用的函数是否有写操作
        if has_write_dependency or calls_with_writes:
            matrix[i][i] = True
    
    # 2. 计算数据依赖：只有读-写、写-读、写-写冲突才构成依赖
    all_vars = set().union(*[func_writes.get(f, set()) for f in all_functions], 
                           *[func_reads.get(f, set()) for f in all_functions])
    
    for var in all_vars:
        writers = [f for f in all_functions if var in func_writes.get(f, set())]
        readers = [f for f in all_functions if var in func_reads.get(f, set())]
        
        # 写-读依赖：写者与读者之间有依赖
        for writer in writers:
            for reader in readers:
                if writer != reader:  # 不同函数之间
                    wi, ri = func_to_index[writer], func_to_index[reader]
                    matrix[wi][ri] = matrix[ri][wi] = True
        
        # 写-写依赖：多个写者之间有依赖
        for i, writer1 in enumerate(writers):
            for writer2 in writers[i+1:]:
                w1i, w2i = func_to_index[writer1], func_to_index[writer2]
                matrix[w1i][w2i] = matrix[w2i][w1i] = True
        
        # 读-读之间不构成依赖
    
    # 3. 调用依赖
    for caller in all_functions:
        for callee in func_calls.get(caller, set()):
            if callee in func_to_index:
                ci, cei = func_to_index[caller], func_to_index[callee]
                matrix[ci][cei] = matrix[cei][ci] = True
    
    # 4. 传递依赖：通过调用关系传播
    # 如果A调用B，B与C有依赖，则A与C也有依赖
    changed = True
    while changed:
        changed = False
        for caller in all_functions:
            caller_idx = func_to_index[caller]
            for callee in func_calls.get(caller, set()):
                if callee in func_to_index:
                    callee_idx = func_to_index[callee]
                    # 将callee的依赖传播给caller
                    for k in range(n):
                        if matrix[callee_idx][k] and not matrix[caller_idx][k]:
                            matrix[caller_idx][k] = True
                            matrix[k][caller_idx] = True
                            changed = True
    
    return matrix
def print_matrix(matrix, all_functions):
    """打印依赖关系矩阵（上三角形式）"""
    if not all_functions:
        print("未找到函数定义")
        return

    padding = max(len(name) for name in all_functions) + 2
    
    # 打印表头
    print(f"{'':{padding}}", end="")
    for func_name in all_functions:
        print(f"{func_name:<{padding}}", end="")
    print("\n" + "-" * (padding * (len(all_functions) + 1)))

    # 打印矩阵
    for i, row in enumerate(matrix):
        print(f"{all_functions[i]:<{padding}}", end="")
        print(" " * padding * i, end="")
        for j in range(i, len(all_functions)):
            cell = "T" if matrix[i][j] else "F"
            print(f"{cell:<{padding}}", end="")
        print()

def main():
    if len(sys.argv) != 2:
        print(f"用法: python {sys.argv[0]} <llvm_ir_file.ll>")
        sys.exit(1)

    try:
        with open(sys.argv[1], 'r') as f:
            llvm_ir_code = f.read()
    except FileNotFoundError:
        print(f"错误: 找不到文件 '{sys.argv[1]}'")
        sys.exit(1)

    functions, calls, reads, writes = analyze_llvm_ir(llvm_ir_code)
    matrix = build_dependency_matrix(functions, calls, reads, writes)
    
    print(f"函数依赖关系分析结果 (文件: {sys.argv[1]}):\n")
    print_matrix(matrix, functions)

if __name__ == "__main__":
    main()