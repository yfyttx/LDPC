cmake_minimum_required(VERSION 3.10)
project(LDPC_Project CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 包含头文件路径
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories("/usr/include/eigen3") # 可选

# 自动查找所有源文件
file(GLOB_RECURSE LIB_SOURCES "src/*.cpp")

# 移除包含 main 函数的文件，防止多重定义
list(REMOVE_ITEM LIB_SOURCES 
    "${CMAKE_SOURCE_DIR}/src/main.cpp" 
    "${CMAKE_SOURCE_DIR}/src/generator.cpp"
)

# 1. 矩阵生成器
add_executable(ldpc_gen src/generator.cpp ${LIB_SOURCES})
target_compile_definitions(ldpc_gen PRIVATE PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(ldpc_gen fftw3 m)

# 2. 仿真主程序
add_executable(ldpc_sim src/main.cpp ${LIB_SOURCES})
target_compile_definitions(ldpc_sim PRIVATE PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(ldpc_sim fftw3 m)
