if(BUILD_TESTING)
    add_test(NAME agc_driver_stable_address_space_verified COMMAND agc_driver_stable_address_space_tests)
    set_tests_properties(agc_driver_stable_address_space_verified PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_STABLE_ADDRESS_SPACE=1;APS5_VERIFY_STABLE_ADDRESS_SPACE=1;APS5_PROFILE_DRAW=1"
        SKIP_RETURN_CODE 77 TIMEOUT 120 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_stable_address_space_patched COMMAND agc_driver_stable_address_space_tests)
    set_tests_properties(agc_driver_stable_address_space_patched PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_STABLE_ADDRESS_SPACE=1;APS5_PATCH_ADDRESS_SPACE=1;APS5_VERIFY_PATCH_ADDRESS_SPACE=2"
        SKIP_RETURN_CODE 77 TIMEOUT 120 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_short_gpu_lock_stable_space COMMAND agc_driver_short_gpu_lock_tests)
    set_tests_properties(agc_driver_short_gpu_lock_stable_space PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_SHORT_GPU_LOCK=1;APS5_PROFILE_DRAW=1;APS5_STABLE_ADDRESS_SPACE=1;APS5_SPACE_TRIM_LEASE=1"
        SKIP_RETURN_CODE 77 TIMEOUT 120 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_stable_address_space_verified agc_driver_stable_address_space_patched agc_driver_short_gpu_lock_stable_space PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
