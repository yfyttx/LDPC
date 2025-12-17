cmake_minimum_required(VERSION 3.10)
project(LDPC_Project CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories("/usr/include/eigen3")

# 找到所有源文件，但排除 main.cpp 和 generator.cpp
# 因为它们包含 main 函数，不能同时链接到一个程序里
file(GLOB_RECURSE LIB_SOURCES "src/*.cpp")
list(REMOVE_ITEM LIB_SOURCES 
    "${CMAKE_SOURCE_DIR}/src/main.cpp" 
    "${CMAKE_SOURCE_DIR}/src/generator.cpp"
)

# --- 1. 矩阵生成器 (generator) ---
add_executable(ldpc_gen src/generator.cpp ${LIB_SOURCES})
target_compile_definitions(ldpc_gen PRIVATE PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(ldpc_gen fftw3 m)

# --- 2. 仿真器 (simulator) ---
add_executable(ldpc_sim src/main.cpp ${LIB_SOURCES})
target_compile_definitions(ldpc_sim PRIVATE PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(ldpc_sim fftw3 m)
