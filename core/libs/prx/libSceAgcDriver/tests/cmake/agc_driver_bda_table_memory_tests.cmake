if(BUILD_TESTING)
    add_test(NAME agc_driver_bda_table_memory_device_local COMMAND agc_driver_bda_table_memory_tests)
    set_tests_properties(agc_driver_bda_table_memory_device_local PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_BDA_TABLE_DEVICE_LOCAL=1"
        SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_bda_table_memory_patched COMMAND agc_driver_bda_table_memory_tests)
    set_tests_properties(agc_driver_bda_table_memory_patched PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_BDA_TABLE_DEVICE_LOCAL=1;APS5_PATCH_ADDRESS_SPACE=1;APS5_INCREMENTAL_ADDRESS_SPACE=1;APS5_STABLE_ADDRESS_SPACE=1"
        SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_bda_table_memory_cheap_prepare COMMAND agc_driver_bda_table_memory_tests)
    set_tests_properties(agc_driver_bda_table_memory_cheap_prepare PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_BDA_TABLE_DEVICE_LOCAL=1;APS5_CHEAP_COMPUTE_PREPARE=1"
        SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_driver_incremental_address_space_table_device_local COMMAND agc_driver_incremental_address_space_tests)
    set_tests_properties(agc_driver_incremental_address_space_table_device_local PROPERTIES
        ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_BDA_TABLE_DEVICE_LOCAL=1;APS5_INCREMENTAL_ADDRESS_SPACE=1;APS5_VERIFY_INCREMENTAL_ADDRESS_SPACE=1"
        SKIP_RETURN_CODE 77 TIMEOUT 300 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    add_test(NAME agc_bda_staging_table_device_local COMMAND agc_driver_recorder_tests --bda-staging-only)
    set_tests_properties(agc_bda_staging_table_device_local PROPERTIES
        ENVIRONMENT "APS5_BDA_TABLE_DEVICE_LOCAL=1" SKIP_RETURN_CODE 77 TIMEOUT 30)
    if(WIN32)
        set_tests_properties(agc_driver_bda_table_memory_device_local agc_driver_bda_table_memory_patched agc_driver_bda_table_memory_cheap_prepare agc_driver_incremental_address_space_table_device_local agc_bda_staging_table_device_local PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>")
    endif()
endif()
