cmake_minimum_required(VERSION 3.19)

project(xdiag_application)

# 搜索xdiag库
find_package(xdiag REQUIRED HINTS "/home/ls/Documents/TextXdiag2/xdiag-0.4.1/install")   #local


# 添加 ARPACK 库 Local 路径
find_library(ARPACK_LIBRARY NAMES arpack PATHS /usr/lib /usr/local/lib)    #local ARPACK 库路径

if(NOT ARPACK_LIBRARY)
    message(FATAL_ERROR "ARPACK library not found!")
endif()

# mkl库路径
include_directories(/opt/intel/oneapi/mkl/latest/include)      #local

# 头文件目录
include_directories(${PROJECT_SOURCE_DIR}/include)

link_directories(/opt/intel/oneapi/mkl/latest/lib/intel64)            #local

# 设置库输出目录
set(LIBRARY_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin)

# 设置可执行文件输出目录
set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/build)

# 搜索源文件
aux_source_directory(${PROJECT_SOURCE_DIR}/src SRC_LIST)

# 添加调试标志
set(CMAKE_BUILD_TYPE Debug)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0")

# 生成可执行文件
add_executable(my_pro ${SRC_LIST})

#target_link_libraries(my_pro PRIVATE xdiag::xdiag mkl_rt pthread m dl)

target_link_libraries(my_pro PRIVATE
    xdiag::xdiag
    mkl_intel_lp64 mkl_sequential mkl_core  # MKL 库
    ${ARPACK_LIBRARY}                       # ARPACK 库
    gfortran                                # Fortran 运行时库
    pthread m dl
)
