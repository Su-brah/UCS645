cmake_minimum_required(VERSION 3.16)
project(IMGA_OpenMP CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

add_executable(imga
    src/Main.cpp
    src/DataLoader.cpp
    src/Fitness.cpp
    src/Island.cpp
    src/Topology.cpp
    src/Metrics.cpp
)

target_include_directories(imga PRIVATE include)
target_link_libraries(imga PRIVATE OpenMP::OpenMP_CXX)
