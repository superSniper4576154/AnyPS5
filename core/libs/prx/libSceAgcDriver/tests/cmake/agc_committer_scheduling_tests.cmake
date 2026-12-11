add_test_executable(agc_committer_scheduling_tests EXCLUDE_FROM_ALL tests/CommitterScheduling.cpp)
target_include_directories(agc_committer_scheduling_tests PRIVATE ${LIBS_INCLUDE_DIR} ${CMAKE_SOURCE_DIR}/core/shader/recompiler ${ANYPS5_VULKAN_HEADERS_INCLUDE_DIR})
target_link_libraries(agc_committer_scheduling_tests PRIVATE libSceAgcDriver libc)
set_target_properties(agc_committer_scheduling_tests PROPERTIES CXX_EXTENSIONS OFF)
configure_windows_unwind(agc_committer_scheduling_tests)

if(BUILD_TESTING)
    set_target_properties(agc_committer_scheduling_tests PROPERTIES EXCLUDE_FROM_ALL OFF)
    add_test(NAME agc_committer_scheduling COMMAND agc_committer_scheduling_tests)
    set_tests_properties(agc_committer_scheduling PROPERTIES TIMEOUT 120)
    if(WIN32)
        set_tests_properties(agc_committer_scheduling PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
    foreach(agcSampledArenaTest IN ITEMS agc_driver_bda_table_memory agc_driver_bda_page_index)
        add_test(NAME ${agcSampledArenaTest}_sampled_arena_sizes COMMAND ${agcSampledArenaTest}_tests)
        set_tests_properties(${agcSampledArenaTest}_sampled_arena_sizes PROPERTIES
            ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_PROFILE_DRAW=1;APS5_SAMPLED_BDA_ARENA_SIZES=1"
            SKIP_RETURN_CODE 77 TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
        if(WIN32)
            set_tests_properties(${agcSampledArenaTest}_sampled_arena_sizes PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        endif()
    endforeach()
    foreach(agcSizeClassTest IN ITEMS agc_driver_bda_table_memory agc_driver_bda_page_index agc_driver_bda_span_reads)
        add_test(NAME ${agcSizeClassTest}_table_shared_ranges COMMAND ${agcSizeClassTest}_tests)
        set_tests_properties(${agcSizeClassTest}_table_shared_ranges PROPERTIES
            ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_PATCH_ADDRESS_SPACE=1;APS5_BDA_TABLE_SHARED_RANGES=1;APS5_BDA_TABLE_WIDE_HASH=1"
            SKIP_RETURN_CODE 77 TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
        if(WIN32)
            set_tests_properties(${agcSizeClassTest}_table_shared_ranges PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        endif()
        add_test(NAME ${agcSizeClassTest}_table_direct_write COMMAND ${agcSizeClassTest}_tests)
        set_tests_properties(${agcSizeClassTest}_table_direct_write PROPERTIES
            ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_BDA_TABLE_DEVICE_LOCAL=1;APS5_PATCH_ADDRESS_SPACE=1;APS5_BDA_TABLE_DIRECT_WRITE=1;APS5_BDA_TABLE_WIDE_HASH=1"
            SKIP_RETURN_CODE 77 TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
        if(WIN32)
            set_tests_properties(${agcSizeClassTest}_table_direct_write PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        endif()
        add_test(NAME ${agcSizeClassTest}_table_size_classes COMMAND ${agcSizeClassTest}_tests)
        set_tests_properties(${agcSizeClassTest}_table_size_classes PROPERTIES
            ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_PROFILE_DRAW=1;APS5_BDA_TABLE_SIZE_CLASSES=1"
            SKIP_RETURN_CODE 77 TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
        if(WIN32)
            set_tests_properties(${agcSizeClassTest}_table_size_classes PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        endif()
    endforeach()
    foreach(agcPriorityTest IN ITEMS agc_driver_draw_pipeline_producer_wake agc_driver_short_gpu_lock agc_driver_wait_idle_queue_locks agc_driver_exact_barriers)
        add_test(NAME ${agcPriorityTest}_lock_priority COMMAND ${agcPriorityTest}_tests)
        set_tests_properties(${agcPriorityTest}_lock_priority PROPERTIES
            ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_COMMITTER_LOCK_PRIORITY=2;APS5_PROFILE_COMMITTER_STALLS=1"
            SKIP_RETURN_CODE 77 TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
        if(WIN32)
            set_tests_properties(${agcPriorityTest}_lock_priority PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
        endif()
    endforeach()
endif()
