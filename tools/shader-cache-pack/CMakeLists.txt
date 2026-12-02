cmake_minimum_required(VERSION 3.20)
if(NOT DEFINED PROJECT_NAME)
    project(shader_cache_pack LANGUAGES C CXX)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    include(CTest)
endif()

if(NOT TARGET shader_cache_store)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../core/shader/cache ${CMAKE_CURRENT_BINARY_DIR}/cache)
endif()

add_library(shader_cache_pack_core STATIC EXCLUDE_FROM_ALL
        EntryAnalysis.cpp
        PackBuild.cpp)
target_include_directories(shader_cache_pack_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(shader_cache_pack_core PUBLIC shader_cache_store)
set_target_properties(shader_cache_pack_core PROPERTIES CXX_EXTENSIONS OFF)

add_executable(shader_cache_pack EXCLUDE_FROM_ALL main.cpp)
target_link_libraries(shader_cache_pack PRIVATE shader_cache_pack_core)
set_target_properties(shader_cache_pack PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_shader_cache_test(shader_cache_pack_analysis_tests shader_cache_pack_core tests/AnalysisTests.cpp)
    add_shader_cache_test(shader_cache_pack_build_tests shader_cache_pack_core tests/PackBuildTests.cpp)
endif()
