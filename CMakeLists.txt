cmake_minimum_required(VERSION 3.10)
project(LDPC_Project CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- 1. 查找依赖库 ---
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_library(FFTW3_LIB fftw3 REQUIRED)

# --- 2. 包含头文件路径 ---
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${EIGEN3_INCLUDE_DIRS})

# --- 3. 收集源文件 ---
file(GLOB_RECURSE LIB_SOURCES "src/*.cpp")

# 移除包含 main 函数的文件，防止多重定义冲突
list(REMOVE_ITEM LIB_SOURCES 
    "${CMAKE_SOURCE_DIR}/src/main.cpp" 
    "${CMAKE_SOURCE_DIR}/src/generator.cpp"
    "${CMAKE_SOURCE_DIR}/src/main_simulation.cpp"
)

# --- 4. 生成可执行文件 ---

# A. 矩阵生成器 (ldpc_gen)
add_executable(ldpc_gen src/generator.cpp ${LIB_SOURCES})
# [修复关键点] 定义项目根目录宏，供 C++ 代码使用
target_compile_definitions(ldpc_gen PRIVATE PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(ldpc_gen PRIVATE Eigen3::Eigen ${FFTW3_LIB} m)

# B. 仿真主程序 (ldpc_sim)
add_executable(ldpc_sim src/main.cpp ${LIB_SOURCES})
# 同时也给 sim 程序加上这个定义，防止未来需要用到
target_compile_definitions(ldpc_sim PRIVATE PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(ldpc_sim PRIVATE Eigen3::Eigen ${FFTW3_LIB} m)
