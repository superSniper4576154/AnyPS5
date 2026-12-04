if(BUILD_TESTING)
    add_test(NAME agc_driver_incremental_address_space_verified COMMAND agc_driver_incremental_address_space_tests)
    set_tests_properties(agc_driver_incremental_address_space_verified PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_INCREMENTAL_ADDRESS_SPACE=1;APS5_VERIFY_INCREMENTAL_ADDRESS_SPACE=1;APS5_PROFILE_DRAW=1"
        SKIP_RETURN_CODE 77 TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_incremental_address_space_combined COMMAND agc_driver_incremental_address_space_tests)
    set_tests_properties(agc_driver_incremental_address_space_combined PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_INCREMENTAL_ADDRESS_SPACE=1;APS5_VERIFY_INCREMENTAL_ADDRESS_SPACE=3;APS5_PATCH_ADDRESS_SPACE=1;APS5_SPACE_TRIM_LEASE=1;APS5_SPACE_GENERATION_BUMP=1;APS5_STABLE_ADDRESS_SPACE=1;APS5_FAST_DISPATCH_PROLOGUE=1;APS5_RUNTIME_IMAGE_DESCRIPTORS=1;APS5_SHORT_GPU_LOCK=1"
        SKIP_RETURN_CODE 77 TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_short_gpu_lock_incremental_space COMMAND agc_driver_short_gpu_lock_tests)
    set_tests_properties(agc_driver_short_gpu_lock_incremental_space PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_SHORT_GPU_LOCK=1;APS5_PROFILE_DRAW=1;APS5_INCREMENTAL_ADDRESS_SPACE=1;APS5_VERIFY_INCREMENTAL_ADDRESS_SPACE=2"
        SKIP_RETURN_CODE 77 TIMEOUT 120 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_host_import_validity_incremental COMMAND agc_driver_graphics_tests --host-import-validity)
    add_test(NAME agc_address_copy_cap_incremental COMMAND agc_driver_graphics_tests --address-copy-cap)
    set_tests_properties(agc_host_import_validity_incremental agc_address_copy_cap_incremental PROPERTIES
        ENVIRONMENT "APS5_INCREMENTAL_ADDRESS_SPACE=1" TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_driver_incremental_address_space_verified agc_driver_incremental_address_space_combined agc_driver_short_gpu_lock_incremental_space agc_host_import_validity_incremental agc_address_copy_cap_incremental PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
