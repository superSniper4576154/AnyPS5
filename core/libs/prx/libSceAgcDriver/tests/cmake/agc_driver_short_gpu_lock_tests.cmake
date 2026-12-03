if(BUILD_TESTING)
    add_test(NAME agc_driver_short_gpu_lock_profiled COMMAND agc_driver_short_gpu_lock_tests)
    set_tests_properties(agc_driver_short_gpu_lock_profiled PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_SHORT_GPU_LOCK=1;APS5_PROFILE_DRAW=1" SKIP_RETURN_CODE 77 TIMEOUT 120 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_short_gpu_lock_profiled PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
